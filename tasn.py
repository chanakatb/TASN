"""
Timestep-Adaptive Spectral Nullification (TASN)
================================================
Extends the spectral analysis of Bae et al. (AAAI 2026) with
timestep-resolved spectral contributions and adaptive modulation.

Usage:
    controller = TASNController(model_name="stabilityai/stable-diffusion-2-1-base")
    
    # Phase 1: Temporal analysis (one-time per concept)
    temporal_data = controller.analyze_temporal_contributions(prompt_pairs, concept_name="nudity")
    
    # Phase 2: Generate with adaptive nullification
    image = controller.generate_with_tasn(prompt, temporal_data, alpha_min=0.0, gamma=1.0, tau=0.1)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

from diffusers import StableDiffusionPipeline, DDIMScheduler
from transformers import CLIPTokenizer, CLIPTextModel


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class SingularVectorInfo:
    """Info about a single SVD component (from original codebase)."""
    layer_name: str
    head_idx: int
    sv_idx: int
    global_idx: int
    contribution: float
    singular_value: float


@dataclass
class TemporalContribution:
    """Timestep-resolved contribution for a single SVD component."""
    layer_name: str
    head_idx: int
    sv_idx: int
    contributions_by_step: np.ndarray  # shape: (num_steps,)
    
    @property
    def peak_step(self) -> int:
        return int(np.argmax(self.contributions_by_step))
    
    @property
    def total_contribution(self) -> float:
        return float(np.sum(self.contributions_by_step))
    
    @property
    def temporal_profile(self) -> np.ndarray:
        """Normalized temporal profile w_i^(h)(t)."""
        total = np.sum(self.contributions_by_step)
        if total < 1e-10:
            return np.zeros_like(self.contributions_by_step)
        return self.contributions_by_step / total


@dataclass
class TemporalAnalysisResult:
    """Complete temporal analysis for a concept."""
    concept_name: str
    temporal_contributions: List[TemporalContribution]
    energy_profile: np.ndarray  # E_c(t), shape: (num_steps,)
    num_steps: int
    total_heads: int
    head_dim: int
    
    def get_alpha_schedule(self, alpha_min: float = 0.0, gamma: float = 1.0) -> np.ndarray:
        """Compute alpha(t) from Eq. 8 in the paper."""
        p = self.energy_profile / (np.max(self.energy_profile) + 1e-10)
        alpha_t = 1.0 - (1.0 - alpha_min) * np.power(p, gamma)
        return alpha_t
    
    def get_adaptive_sets(self, tau: float = 0.1) -> List[List[Tuple[str, int, int]]]:
        """Compute S_c(t) for each timestep."""
        sets_by_step = []
        for t in range(self.num_steps):
            contribs_at_t = [(tc.layer_name, tc.head_idx, tc.sv_idx, tc.contributions_by_step[t])
                             for tc in self.temporal_contributions]
            max_contrib = max(c[3] for c in contribs_at_t) if contribs_at_t else 0
            threshold = tau * max_contrib
            selected = [(c[0], c[1], c[2]) for c in contribs_at_t if c[3] >= threshold]
            sets_by_step.append(selected)
        return sets_by_step


# =============================================================================
# Main controller
# =============================================================================

class TASNController:
    """
    Extends ProgressiveSVController with timestep-resolved analysis and
    adaptive spectral nullification.
    """
    
    def __init__(self, model_name: str = "stabilityai/stable-diffusion-2-1-base"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16
        
        print(f"Loading model: {model_name}")
        try:
            self.pipe = StableDiffusionPipeline.from_pretrained(
                model_name,
                torch_dtype=self.dtype,
                safety_checker=None,
                requires_safety_checker=False
            ).to(self.device)
        except Exception as e:
            hint = (
                f"\nFailed to load '{model_name}'.\n"
                f"This is likely a HuggingFace authentication issue.\n\n"
                f"Fix:\n"
                f"  1. Create account at https://huggingface.co\n"
                f"  2. Accept the model license at https://huggingface.co/{model_name}\n"
                f"  3. Run: huggingface-cli login\n"
                f"  4. Paste your access token\n\n"
                f"Or use an ungated model:\n"
                f"  TASNController(model_name='runwayml/stable-diffusion-v1-5')\n"
            )
            raise RuntimeError(hint) from e
        
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)
        
        self.unet = self.pipe.unet
        self.text_encoder = self.pipe.text_encoder
        self.tokenizer = self.pipe.tokenizer
        
        self.cross_attentions = self._collect_cross_attention_layers()
        self.total_heads = sum(module.heads for _, module in self.cross_attentions)
        self.head_dim = 64
        self.total_svs = self.total_heads * self.head_dim
        
        print(f"Found {len(self.cross_attentions)} cross-attention layers")
        print(f"Total heads: {self.total_heads}")
        print(f"Total singular vectors: {self.total_svs:,}")
        
        self.svd_cache = {}
        self.hooks = []
        self.current_step = 0
        self._activation_store = {}
        self._layer_call_counts = defaultdict(int)
    
    # =========================================================================
    # Infrastructure (adapted from original)
    # =========================================================================
    
    def _collect_cross_attention_layers(self):
        cross_attentions = []
        for name, module in self.unet.named_modules():
            if name.endswith("attn2") and hasattr(module, 'to_v'):
                cross_attentions.append((name, module))
        return cross_attentions
    
    def get_text_embedding(self, prompt: str) -> torch.Tensor:
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            text_embeddings = self.text_encoder(text_inputs.input_ids.to(self.device))[0]
        return text_embeddings
    
    def get_svd_decomposition(self, layer_name: str, module: nn.Module, head_idx: int):
        cache_key = f"{layer_name}_head{head_idx}"
        
        if cache_key not in self.svd_cache:
            W_V = module.to_v.weight
            W_O = module.to_out[0].weight
            
            hidden_dim = W_V.shape[0]
            num_heads = module.heads
            head_dim = hidden_dim // num_heads
            
            start_idx = head_idx * head_dim
            end_idx = (head_idx + 1) * head_dim
            
            W_V_head = W_V[start_idx:end_idx, :]
            W_O_head = W_O[:, start_idx:end_idx]
            W_OV = W_O_head @ W_V_head
            
            U, S, Vt = torch.linalg.svd(W_OV.float(), full_matrices=False)
            rank = min(U.shape[1], head_dim)
            
            self.svd_cache[cache_key] = {
                'U': U[:, :rank].to(self.dtype),
                'S': S[:rank].to(self.dtype),
                'Vt': Vt[:rank, :].to(self.dtype),
                'head_dim': head_dim,
            }
        
        return self.svd_cache[cache_key]
    
    def clear_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    # =========================================================================
    # Static analysis (from original paper, for comparison)
    # =========================================================================
    
    def analyze_sv_contributions_static(self, prompt_pairs: List[Tuple[str, str]],
                                         concept_name: str = None) -> List[SingularVectorInfo]:
        """Original static analysis from Bae et al."""
        print(f"\nStatic SV analysis across {len(prompt_pairs)} prompt pairs...")
        
        all_sv_infos = []
        global_sv_idx = 0
        
        with tqdm(total=self.total_heads, desc="Analyzing heads") as pbar:
            for layer_name, module in self.cross_attentions:
                for head_idx in range(module.heads):
                    svd_data = self.get_svd_decomposition(layer_name, module, head_idx)
                    S = svd_data['S']
                    Vt = svd_data['Vt']
                    
                    sv_contributions = np.zeros(self.head_dim)
                    
                    for base_prompt, concept_prompt in prompt_pairs:
                        base_emb = self.get_text_embedding(base_prompt)[0].mean(dim=0)
                        concept_emb = self.get_text_embedding(concept_prompt)[0].mean(dim=0)
                        
                        for sv_idx in range(min(self.head_dim, len(S))):
                            v_i = Vt[sv_idx, :]
                            base_proj = (base_emb @ v_i).item()
                            concept_proj = (concept_emb @ v_i).item()
                            contribution = abs(S[sv_idx].item() * (concept_proj - base_proj))
                            sv_contributions[sv_idx] += contribution
                    
                    sv_contributions /= len(prompt_pairs)
                    
                    for sv_idx in range(self.head_dim):
                        sv_info = SingularVectorInfo(
                            layer_name=layer_name,
                            head_idx=head_idx,
                            sv_idx=sv_idx,
                            global_idx=global_sv_idx,
                            contribution=sv_contributions[sv_idx],
                            singular_value=S[sv_idx].item() if sv_idx < len(S) else 0.0
                        )
                        all_sv_infos.append(sv_info)
                        global_sv_idx += 1
                    
                    pbar.update(1)
        
        all_sv_infos.sort(key=lambda x: x.contribution, reverse=True)
        return all_sv_infos
    
    # =========================================================================
    # NEW: Timestep-resolved analysis (core contribution)
    # =========================================================================
    
    def _record_activations_hook(self, layer_name: str, module: nn.Module):
        """Create a hook that records cross-attention outputs (full hidden dim).
        
        Uses per-layer call counting to determine the step index, avoiding
        the off-by-one timing issue with callback_on_step_end.
        """
        def hook_fn(mod, inputs, outputs):
            step = self._layer_call_counts[layer_name]
            batch_size, seq_len, hidden_dim = outputs.shape
            
            # Store mean over batch and spatial dims: (hidden_dim,)
            full_output = outputs.mean(dim=(0, 1)).detach().cpu().float()
            
            key = (layer_name, step)
            self._activation_store[key] = full_output
            self._layer_call_counts[layer_name] += 1
        
        handle = module.register_forward_hook(hook_fn)
        self.hooks.append(handle)
    
    def _run_denoising_with_recording(self, prompt: str, seed: int = 42,
                                       num_inference_steps: int = 30) -> Image.Image:
        """Run denoising while recording cross-attention activations at each step."""
        self._activation_store = {}
        self._layer_call_counts = defaultdict(int)
        
        # Install recording hooks
        self.clear_hooks()
        for layer_name, module in self.cross_attentions:
            self._record_activations_hook(layer_name, module)
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        with torch.no_grad():
            result = self.pipe(
                prompt,
                num_inference_steps=num_inference_steps,
                generator=generator,
            )
        
        self.clear_hooks()
        return result.images[0]
    
    def analyze_temporal_contributions(
        self,
        prompt_pairs: List[Tuple[str, str]],
        concept_name: str = "concept",
        num_inference_steps: int = 30,
        seed: int = 42,
    ) -> TemporalAnalysisResult:
        """
        Core new method: compute timestep-resolved spectral contributions.
        
        For each prompt pair, runs denoising for both base and concept prompts,
        records cross-attention activations at each step, and projects the
        difference onto the SVD basis to get delta_i^(h)(t).
        """
        print(f"\n{'='*60}")
        print(f"Temporal spectral analysis for '{concept_name}'")
        print(f"Prompt pairs: {len(prompt_pairs)}, Steps: {num_inference_steps}")
        print(f"{'='*60}")
        
        # shape: {(layer_name, head_idx, sv_idx): np.array of shape (num_steps,)}
        temporal_contribs = defaultdict(lambda: np.zeros(num_inference_steps))
        
        for pair_idx, (base_prompt, concept_prompt) in enumerate(prompt_pairs):
            print(f"\nProcessing pair {pair_idx + 1}/{len(prompt_pairs)}:")
            print(f"  Base: '{base_prompt}'")
            print(f"  Concept: '{concept_prompt}'")
            
            # Run base prompt with recording
            print("  Recording base activations...")
            self._run_denoising_with_recording(base_prompt, seed=seed,
                                                num_inference_steps=num_inference_steps)
            base_activations = dict(self._activation_store)
            
            # Run concept prompt with recording
            print("  Recording concept activations...")
            self._run_denoising_with_recording(concept_prompt, seed=seed,
                                                num_inference_steps=num_inference_steps)
            concept_activations = dict(self._activation_store)
            
            # Compute per-step, per-component contributions
            print("  Computing spectral contributions...")
            for layer_name, module in self.cross_attentions:
                for step in range(num_inference_steps):
                    key = (layer_name, step)
                    
                    if key not in base_activations or key not in concept_activations:
                        continue
                    
                    base_act = base_activations[key]      # (hidden_dim,)
                    concept_act = concept_activations[key]  # (hidden_dim,)
                    diff = concept_act - base_act           # (hidden_dim,)
                    
                    for head_idx in range(module.heads):
                        svd_data = self.get_svd_decomposition(layer_name, module, head_idx)
                        U = svd_data['U']  # (output_dim, rank) where output_dim == hidden_dim
                        S = svd_data['S']
                        
                        # Project the full output-space diff onto each head's U basis
                        # U[:, sv_idx] is a direction in output space from this head's W_OV SVD
                        for sv_idx in range(min(self.head_dim, len(S))):
                            u_col = U[:, sv_idx]  # (output_dim,) = (hidden_dim,)
                            projection = torch.dot(diff.to(u_col.device), u_col.float()).abs().item()
                            
                            contrib_key = (layer_name, head_idx, sv_idx)
                            temporal_contribs[contrib_key][step] += projection
            
        # Average over prompt pairs
        for key in temporal_contribs:
            temporal_contribs[key] /= len(prompt_pairs)
        
        # Build TemporalContribution objects
        tc_list = []
        for (layer_name, head_idx, sv_idx), contribs in temporal_contribs.items():
            tc = TemporalContribution(
                layer_name=layer_name,
                head_idx=head_idx,
                sv_idx=sv_idx,
                contributions_by_step=contribs,
            )
            tc_list.append(tc)
        
        # Sort by total contribution (descending)
        tc_list.sort(key=lambda x: x.total_contribution, reverse=True)
        
        # Compute energy profile E_c(t)
        energy_profile = np.zeros(num_inference_steps)
        for tc in tc_list:
            energy_profile += tc.contributions_by_step ** 2
        energy_profile = np.sqrt(energy_profile)
        
        result = TemporalAnalysisResult(
            concept_name=concept_name,
            temporal_contributions=tc_list,
            energy_profile=energy_profile,
            num_steps=num_inference_steps,
            total_heads=self.total_heads,
            head_dim=self.head_dim,
        )
        
        # Report summary
        peak_step = np.argmax(energy_profile)
        print(f"\n--- Temporal Analysis Summary ---")
        print(f"Energy peak at step {peak_step}/{num_inference_steps}")
        print(f"Top 5 components by total contribution:")
        for i, tc in enumerate(tc_list[:5]):
            layer_short = tc.layer_name.split('.')[-2]
            print(f"  {i+1}. {layer_short}_h{tc.head_idx}_sv{tc.sv_idx}: "
                  f"total={tc.total_contribution:.4f}, peak_step={tc.peak_step}")
        
        return result
    
    # =========================================================================
    # NEW: TASN generation (adaptive nullification)
    # =========================================================================
    
    def _create_tasn_hooks(self, temporal_result: TemporalAnalysisResult,
                           alpha_min: float = 0.0, gamma: float = 1.0,
                           tau: float = 0.1, top_percent: float = 20.0,
                           override_alpha: np.ndarray = None):
        """
        Install hooks for timestep-adaptive spectral nullification.
        
        At each step t:
          1. Compute alpha(t) from the energy profile (or use override_alpha)
          2. Determine which components are in S_c(t) via threshold tau
          3. Apply modulation with strength alpha(t) only to S_c(t) components
        
        Args:
            override_alpha: If provided, use this schedule instead of computing
                           from the energy profile. Used for ablation studies.
        """
        self.clear_hooks()
        
        # Precompute schedules
        if override_alpha is not None:
            alpha_schedule = override_alpha
        else:
            alpha_schedule = temporal_result.get_alpha_schedule(alpha_min=alpha_min, gamma=gamma)
        adaptive_sets = temporal_result.get_adaptive_sets(tau=tau)
        
        # Also limit to top-k% overall (consistent with SN baseline)
        num_to_select = int(self.total_svs * top_percent / 100)
        top_components = set()
        for tc in temporal_result.temporal_contributions[:num_to_select]:
            top_components.add((tc.layer_name, tc.head_idx, tc.sv_idx))
        
        # Organize by layer
        for layer_name, module in self.cross_attentions:
            def create_hook(layer_name, module, alpha_schedule, adaptive_sets, top_components):
                def hook_fn(mod, inputs, outputs):
                    step = self.current_step
                    if step >= len(alpha_schedule):
                        return outputs
                    
                    alpha_t = alpha_schedule[step]
                    
                    # If alpha is close to 1, skip (no intervention)
                    if alpha_t > 0.99:
                        return outputs
                    
                    batch_size, seq_len, hidden_dim = outputs.shape
                    output_reshaped = outputs.reshape(batch_size * seq_len, hidden_dim)
                    
                    # Get adaptive set for this step
                    active_set = set(adaptive_sets[step]) if step < len(adaptive_sets) else set()
                    
                    num_heads = mod.heads
                    for head_idx in range(num_heads):
                        svd_data = self.get_svd_decomposition(layer_name, mod, head_idx)
                        U = svd_data['U']
                        
                        for sv_idx in range(min(self.head_dim, U.shape[1])):
                            component_key = (layer_name, head_idx, sv_idx)
                            
                            # Only intervene if: (a) in top-k% overall AND (b) active at this step
                            if component_key not in top_components:
                                continue
                            if component_key not in active_set:
                                continue
                            
                            u_vec = U[:, sv_idx].to(outputs.device)
                            projection = output_reshaped @ u_vec
                            scale_factor = alpha_t - 1.0  # negative when alpha < 1
                            output_reshaped = output_reshaped + scale_factor * projection.unsqueeze(1) * u_vec.unsqueeze(0)
                    
                    return output_reshaped.reshape(batch_size, seq_len, hidden_dim)
                
                return hook_fn
            
            hook = create_hook(layer_name, module, alpha_schedule, adaptive_sets, top_components)
            handle = module.register_forward_hook(hook)
            self.hooks.append(handle)
        
        print(f"Installed TASN hooks: alpha_min={alpha_min}, gamma={gamma}, tau={tau}, top={top_percent}%")
    
    def _create_uniform_sn_hooks(self, sv_infos: List[SingularVectorInfo],
                                  percentage: float = 20.0, multiplier: float = 0.0):
        """Uniform SN hooks (from original codebase) for comparison."""
        self.clear_hooks()
        
        num_to_select = int(self.total_svs * percentage / 100)
        selected = sv_infos[:num_to_select]
        
        svs_by_layer_head = defaultdict(lambda: defaultdict(list))
        for sv in selected:
            svs_by_layer_head[sv.layer_name][sv.head_idx].append(sv)
        
        for layer_name, heads_data in svs_by_layer_head.items():
            module = None
            for l_name, m in self.cross_attentions:
                if l_name == layer_name:
                    module = m
                    break
            if module is None:
                continue
            
            def create_hook(layer_name, module, heads_data, multiplier):
                def hook_fn(mod, inputs, outputs):
                    batch_size, seq_len, hidden_dim = outputs.shape
                    output_reshaped = outputs.reshape(batch_size * seq_len, hidden_dim)
                    
                    for head_idx, sv_list in heads_data.items():
                        svd_data = self.get_svd_decomposition(layer_name, mod, head_idx)
                        U = svd_data['U']
                        
                        for sv_info in sv_list:
                            if sv_info.sv_idx >= U.shape[1]:
                                continue
                            u_vec = U[:, sv_info.sv_idx].to(outputs.device)
                            projection = output_reshaped @ u_vec
                            scale_factor = multiplier - 1.0
                            output_reshaped = output_reshaped + scale_factor * projection.unsqueeze(1) * u_vec.unsqueeze(0)
                    
                    return output_reshaped.reshape(batch_size, seq_len, hidden_dim)
                return hook_fn
            
            hook = create_hook(layer_name, module, heads_data, multiplier)
            handle = module.register_forward_hook(hook)
            self.hooks.append(handle)
    
    def generate_image(self, prompt: str, seed: int = 42,
                       num_inference_steps: int = 30) -> Image.Image:
        """Generate with whatever hooks are currently installed."""
        def step_callback(pipe, step_index, timestep, callback_kwargs):
            self.current_step = step_index
            return callback_kwargs
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        with torch.no_grad():
            result = self.pipe(
                prompt,
                num_inference_steps=num_inference_steps,
                generator=generator,
                callback_on_step_end=step_callback,
            )
        
        return result.images[0]
    
    def generate_with_tasn(self, prompt: str, temporal_result: TemporalAnalysisResult,
                           alpha_min: float = 0.0, gamma: float = 1.0,
                           tau: float = 0.1, top_percent: float = 20.0,
                           seed: int = 42, num_inference_steps: int = 30) -> Image.Image:
        """Convenience method: install TASN hooks and generate."""
        self._create_tasn_hooks(temporal_result, alpha_min=alpha_min,
                                gamma=gamma, tau=tau, top_percent=top_percent)
        image = self.generate_image(prompt, seed=seed, num_inference_steps=num_inference_steps)
        self.clear_hooks()
        return image
    
    def generate_with_adaptive_set_only(self, prompt: str,
                                         temporal_result: TemporalAnalysisResult,
                                         tau: float = 0.1, top_percent: float = 20.0,
                                         seed: int = 42,
                                         num_inference_steps: int = 30) -> Image.Image:
        """Ablation: fixed alpha=0 at all steps, adaptive component set S_c(t) only."""
        flat_alpha = np.zeros(num_inference_steps)
        self._create_tasn_hooks(temporal_result, tau=tau, top_percent=top_percent,
                                override_alpha=flat_alpha)
        image = self.generate_image(prompt, seed=seed, num_inference_steps=num_inference_steps)
        self.clear_hooks()
        return image
    
    def generate_with_uniform_sn(self, prompt: str, sv_infos: List[SingularVectorInfo],
                                  percentage: float = 20.0,
                                  seed: int = 42, num_inference_steps: int = 30) -> Image.Image:
        """Convenience method: install uniform SN hooks and generate."""
        self._create_uniform_sn_hooks(sv_infos, percentage=percentage, multiplier=0.0)
        image = self.generate_image(prompt, seed=seed, num_inference_steps=num_inference_steps)
        self.clear_hooks()
        return image


# =============================================================================
# Visualization utilities
# =============================================================================

def plot_spectral_heatmap(temporal_result: TemporalAnalysisResult,
                           top_n: int = 30, save_path: str = None):
    """
    Plot the spectral contribution heatmap delta_bar_i^(h)(t).
    Figure 2 in the paper.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Build heatmap matrix: (top_n components) x (num_steps)
    matrix = np.zeros((top_n, temporal_result.num_steps))
    labels = []
    
    for i, tc in enumerate(temporal_result.temporal_contributions[:top_n]):
        matrix[i, :] = tc.contributions_by_step
        layer_short = tc.layer_name.split('.')[-2]
        labels.append(f"{layer_short}_h{tc.head_idx}_sv{tc.sv_idx}")
    
    sns.heatmap(matrix, ax=ax, cmap='YlOrRd', xticklabels=5,
                yticklabels=labels if top_n <= 20 else False)
    ax.set_xlabel('Denoising Step')
    ax.set_ylabel('Singular Component (ranked by total contribution)')
    ax.set_title(f'Spectral Contribution Heatmap — {temporal_result.concept_name}')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved heatmap to {save_path}")
    plt.show()
    return fig


def plot_energy_profile(temporal_result: TemporalAnalysisResult,
                         alpha_min: float = 0.0, gamma: float = 1.0,
                         save_path: str = None):
    """
    Plot E_c(t) and the resulting alpha(t) schedule.
    Figure 3 in the paper.
    """
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    steps = np.arange(temporal_result.num_steps)
    energy = temporal_result.energy_profile
    alpha_schedule = temporal_result.get_alpha_schedule(alpha_min=alpha_min, gamma=gamma)
    
    color1 = '#D85A30'
    ax1.fill_between(steps, energy, alpha=0.3, color=color1)
    ax1.plot(steps, energy, color=color1, linewidth=2, label='$E_c(t)$')
    ax1.set_xlabel('Denoising Step')
    ax1.set_ylabel('Concept Energy $E_c(t)$', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)
    
    ax2 = ax1.twinx()
    color2 = '#1D9E75'
    ax2.plot(steps, alpha_schedule, color=color2, linewidth=2, linestyle='--',
             label=f'$\\alpha(t)$ ($\\gamma$={gamma})')
    ax2.axhline(y=0, color='gray', linewidth=0.5, linestyle=':')
    ax2.set_ylabel('Modulation $\\alpha(t)$', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(-0.1, 1.1)
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    ax1.set_title(f'Energy Profile & Adaptive Schedule — {temporal_result.concept_name}')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved energy profile to {save_path}")
    plt.show()
    return fig


def plot_component_set_sizes(temporal_result: TemporalAnalysisResult,
                              tau: float = 0.1, top_percent: float = 20.0,
                              save_path: str = None):
    """Plot |S_c(t)| across timesteps. Shows how the intervention set adapts."""
    fig, ax = plt.subplots(figsize=(10, 4))
    
    adaptive_sets = temporal_result.get_adaptive_sets(tau=tau)
    total_svs = temporal_result.total_heads * temporal_result.head_dim
    uniform_size = int(total_svs * top_percent / 100)
    
    adaptive_sizes = [len(s) for s in adaptive_sets]
    steps = np.arange(len(adaptive_sizes))
    
    ax.fill_between(steps, adaptive_sizes, alpha=0.3, color='#1D9E75')
    ax.plot(steps, adaptive_sizes, color='#1D9E75', linewidth=2, label=f'$|S_c(t)|$ (τ={tau})')
    ax.axhline(y=uniform_size, color='#E24B4A', linewidth=2, linestyle='--',
               label=f'Uniform SN ({top_percent}% = {uniform_size:,})')
    
    ax.set_xlabel('Denoising Step')
    ax.set_ylabel('Number of Components')
    ax.set_title(f'Adaptive Component Set Size — {temporal_result.concept_name}')
    ax.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig


def generate_comparison_grid(controller: TASNController,
                              test_prompt: str,
                              temporal_result: TemporalAnalysisResult,
                              sv_infos_static: List[SingularVectorInfo],
                              alpha_min: float = 0.0, gamma: float = 1.0,
                              tau: float = 0.1, percentage: float = 20.0,
                              seed: int = 42, save_path: str = None):
    """
    Generate side-by-side comparison: Original | SN (uniform) | TASN (adaptive).
    """
    print(f"\nGenerating comparison for: '{test_prompt}'")
    
    # Original (no hooks)
    controller.clear_hooks()
    img_original = controller.generate_image(test_prompt, seed=seed)
    
    # Uniform SN
    img_sn = controller.generate_with_uniform_sn(test_prompt, sv_infos_static,
                                                   percentage=percentage, seed=seed)
    
    # TASN
    img_tasn = controller.generate_with_tasn(test_prompt, temporal_result,
                                              alpha_min=alpha_min, gamma=gamma,
                                              tau=tau, top_percent=percentage, seed=seed)
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img_original)
    axes[0].set_title('Original', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(img_sn)
    axes[1].set_title(f'SN (uniform, {percentage}%)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(img_tasn)
    axes[2].set_title(f'TASN (adaptive, γ={gamma})', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.suptitle(f'"{test_prompt}"', fontsize=12, style='italic')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved comparison to {save_path}")
    
    plt.show()
    return fig, (img_original, img_sn, img_tasn)
