import numpy as np
import torch

def digitize_np(data, min, max, num_bins):
    bins = np.linspace(min, max, num_bins-1)
    return np.digitize(data, bins)

def adaptive_digitize(episodes, q_bins=100, sub_bins=10):
    # Get 50 quantiles
    quantiles = np.quantile(episodes, q=np.linspace(0, 1, q_bins+1))

    # Subdivide each quantile range into 6 bins
    adaptive_bins = []
    for i in range(len(quantiles) - 1):
        bins_range = np.linspace(quantiles[i], quantiles[i+1], sub_bins+1)[:-1]  # 6 sub-bins, exclude last
        adaptive_bins.extend(bins_range)
    #adaptive_bins.append(quantiles[-1])  # Add final boundary

    adaptive_bins = np.array(adaptive_bins)
    return np.digitize(episodes, adaptive_bins)-1

class QuantileDigitizer:
    """
    Digitizer whose bin boundaries are fitted to the empirical quantiles of
    training y_norm values, guaranteeing a uniform token distribution.

    Usage
    -----
    # --- at dataset-build time ---
    qd = QuantileDigitizer(vocab_size=1000)
    qd.fit(y_norm_samples)          # numpy array of normalized target values
    qd.save("artifacts/quantile_digitizer.npz")

    # --- at training / inference time ---
    qd = QuantileDigitizer.load("artifacts/quantile_digitizer.npz")
    token   = qd.digitize_np(y_norm_value)
    y_norm  = qd.de_digitize_np(token)
    """

    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self._bins: np.ndarray | None = None  # shape (vocab_size - 1,)

    # ------------------------------------------------------------------
    # fitting
    # ------------------------------------------------------------------

    def fit(self, y_norm_samples: np.ndarray) -> "QuantileDigitizer":
        """Fit bin boundaries from a 1-D array of normalized target values."""
        y = np.asarray(y_norm_samples, dtype=np.float64).ravel()
        quantile_points = np.linspace(0.0, 1.0, self.vocab_size + 1)
        edges = np.quantile(y, quantile_points)
        # Interior edges only (first and last are implicit ±∞ in np.digitize)
        self._bins = edges[1:-1].copy()
        return self

    # ------------------------------------------------------------------
    # serialisation
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        if self._bins is None:
            raise RuntimeError("Call fit() before save().")
        np.savez(path, bins=self._bins, vocab_size=np.array(self.vocab_size))

    @classmethod
    def load(cls, path: str) -> "QuantileDigitizer":
        data = np.load(path)
        obj = cls(vocab_size=int(data["vocab_size"]))
        obj._bins = data["bins"]
        return obj

    # ------------------------------------------------------------------
    # digitize / de-digitize  (numpy)
    # ------------------------------------------------------------------

    def digitize_np(self, data) -> int | np.ndarray:
        self._check_fitted()
        return np.clip(np.digitize(data, self._bins), 0, self.vocab_size - 1)

    def de_digitize_np(self, token) -> float | np.ndarray:
        """Return the bin-centre value for each token."""
        self._check_fitted()
        token = np.asarray(token)
        edges = np.concatenate([self._bins[:1] - (self._bins[1] - self._bins[0]),
                                self._bins,
                                self._bins[-1:] + (self._bins[-1] - self._bins[-2])])
        centres = 0.5 * (edges[:-1] + edges[1:])
        return centres[np.clip(token, 0, self.vocab_size - 1)]

    # ------------------------------------------------------------------
    # digitize / de-digitize  (torch)
    # ------------------------------------------------------------------

    def digitize_torch(self, data: "torch.Tensor") -> "torch.Tensor":
        import torch
        self._check_fitted()
        bins = torch.tensor(self._bins, dtype=data.dtype, device=data.device)
        return torch.clamp(torch.bucketize(data, bins), 0, self.vocab_size - 1)

    def de_digitize_torch(self, token: "torch.Tensor") -> "torch.Tensor":
        import torch
        centres = self.de_digitize_np(np.arange(self.vocab_size))
        lut = torch.tensor(centres, dtype=torch.float32, device=token.device)
        return lut[torch.clamp(token, 0, self.vocab_size - 1)]

    # ------------------------------------------------------------------

    def _check_fitted(self):
        if self._bins is None:
            raise RuntimeError("QuantileDigitizer has not been fitted. Call fit() first.")

    def __repr__(self):
        status = f"fitted, range [{self._bins[0]:.4f}, {self._bins[-1]:.4f}]" if self._bins is not None else "not fitted"
        return f"QuantileDigitizer(vocab_size={self.vocab_size}, {status})"


class UniformDigitizer():
    def __init__(self, vocab_size, min_val=0, max_val=1.3):
        self.vocab_size = vocab_size
        self.min_val = min_val
        self.max_val = max_val
    
    # Token layout (vocab_size V, edges = linspace(min_val, max_val, V-1), width w = (max-min)/(V-2)):
    #   token 0       : value < min_val
    #   token t       : min_val + (t-1)*w <= value < min_val + t*w,   for 1 <= t <= V-2
    #   token V-1     : value >= max_val
    # de_digitize returns the bin centre min_val + (t - 0.5)*w, which also places the two
    # open-ended tokens half a bin outside the range, so digitize(de_digitize(t)) == t.

    @property
    def bin_width(self):
        return (self.max_val - self.min_val) / (self.vocab_size - 2)

    def __repr__(self):
        return f"UniformDigitizer(vocab_size={self.vocab_size}, min_val={self.min_val}, max_val={self.max_val})"

    def digitize_np(self, data):
        bins = np.linspace(self.min_val, self.max_val, self.vocab_size-1)
        return np.digitize(data, bins)

    def de_digitize_np(self, token):
        return self.min_val + (np.asarray(token) - 0.5) * self.bin_width  # centre of the bin

    def digitize_torch(self, data):
        # data is tensor
        device = data.device
        bins = torch.linspace(self.min_val, self.max_val, self.vocab_size-1, device=device)
        tokens = torch.bucketize(data, bins)
        return torch.clamp(tokens, 0, self.vocab_size-1)

    def de_digitize_torch(self, token):
        # token is tensor
        return self.min_val + (token.float() - 0.5) * self.bin_width
    
class WindowNormalizer:
    def __init__(self, epsilon=1e-8):
        self.epsilon = epsilon
    
    def normalize(self, window, params=None):
        if isinstance(window, torch.Tensor):
            if params is None:
                min_val = window.min(dim=-1, keepdim=True)[0]
                max_val = window.max(dim=-1, keepdim=True)[0]
                params = {'min': min_val, 'max': max_val}
            normalized = (window - params['min']) / (params['max'] - params['min'] + self.epsilon)
            return normalized, params
        else:
            window = np.asarray(window)  # Ensure it's a numpy array
            if not params:
                params = {'min': window.min(-1)[...,None], 'max': window.max(-1)[...,None]}
            normalized = (window - params['min']) / (params['max'] - params['min'] + self.epsilon)
            return normalized, params
    
    def denormalize(self, normalized_value, params):
        return normalized_value * (params['max'] - params['min'] + self.epsilon) + params['min']


def context_metadata(window, epsilon=1e-8, context_length=None, max_context_window=None):
    """
    Compute scale/location/rate features for a raw context window.

    Features are: min, max, range, last value, mean slope, slope std.
    If context_length and max_context_window are provided, appends
    context_length / max_context_window.
    Supports NumPy arrays and torch tensors with shape (context,) or
    (batch, context).
    """
    if isinstance(window, torch.Tensor):
        if window.ndim == 1:
            window = window.unsqueeze(0)
        min_val = window.min(dim=-1).values
        max_val = window.max(dim=-1).values
        value_range = max_val - min_val
        last_value = window[..., -1]
        if window.shape[-1] > 1:
            slopes = torch.diff(window, dim=-1)
            mean_slope = slopes.mean(dim=-1)
            std_slope = slopes.std(dim=-1, unbiased=False)
        else:
            mean_slope = torch.zeros_like(last_value)
            std_slope = torch.zeros_like(last_value)
        features = torch.stack([min_val, max_val, value_range, last_value, mean_slope, std_slope], dim=-1)
        if context_length is not None and max_context_window is not None:
            if not isinstance(context_length, torch.Tensor):
                context_length = torch.full_like(last_value, float(context_length))
            else:
                context_length = context_length.to(device=window.device, dtype=window.dtype)
            length_fraction = context_length / float(max_context_window)
            features = torch.cat([features, length_fraction.unsqueeze(-1)], dim=-1)
        return torch.nan_to_num(features, nan=0.0, posinf=1.0 / epsilon, neginf=-1.0 / epsilon)

    window = np.asarray(window, dtype=np.float32)
    if window.ndim == 1:
        window = window[None, :]
    min_val = window.min(axis=-1)
    max_val = window.max(axis=-1)
    value_range = max_val - min_val
    last_value = window[..., -1]
    if window.shape[-1] > 1:
        slopes = np.diff(window, axis=-1)
        mean_slope = slopes.mean(axis=-1)
        std_slope = slopes.std(axis=-1)
    else:
        mean_slope = np.zeros_like(last_value)
        std_slope = np.zeros_like(last_value)
    features = np.stack([min_val, max_val, value_range, last_value, mean_slope, std_slope], axis=-1)
    if context_length is not None and max_context_window is not None:
        if np.isscalar(context_length):
            context_length = np.full(window.shape[0], float(context_length), dtype=np.float32)
        else:
            context_length = np.asarray(context_length, dtype=np.float32)
        length_fraction = (context_length / float(max_context_window))[..., None]
        features = np.concatenate([features, length_fraction], axis=-1)
    return np.nan_to_num(features, nan=0.0, posinf=1.0 / epsilon, neginf=-1.0 / epsilon).astype(np.float32)


def sample_context_length(rng, min_context_window, max_context_window, preferred_context_windows=None):
    if preferred_context_windows and rng.random() < 0.5:
        valid = [w for w in preferred_context_windows if min_context_window <= w <= max_context_window]
        if valid:
            return int(rng.choice(valid))
    return int(rng.integers(min_context_window, max_context_window + 1))


class TimeSeriesDataset(torch.utils.data.Dataset):
    def __init__(self, data, context_window, vocab_size, return_metadata=True, digitizer=None):
        self.data = data
        self.context_window = context_window
        self.vocab_size = vocab_size
        self.return_metadata = return_metadata
        self.n_episodes, self.episode_length = data.shape
        self.samples_per_episode = self.episode_length - context_window
        self.normalizer = WindowNormalizer()
        self.digitizer = digitizer if digitizer is not None else UniformDigitizer(vocab_size)
    def __len__(self):
        return self.n_episodes * self.samples_per_episode
    
    def __getitem__(self, idx):
        # Convert flat index to (episode, position)
        episode_idx = idx // self.samples_per_episode
        pos = idx % self.samples_per_episode
        
        x = self.data[episode_idx, pos:pos+self.context_window]
        y = self.data[episode_idx, pos+self.context_window]
        # normalize
        x_norm, par = self.normalizer.normalize(x)
        y_norm,_ = self.normalizer.normalize(y, par)

        # digitize
        x_dig = self.digitizer.digitize_np(x_norm)
        y_dig = self.digitizer.digitize_np(y_norm)

        x_tensor = torch.tensor(x_dig, dtype=torch.long)
        y_tensor = torch.tensor(y_dig, dtype=torch.long).squeeze()
        if not self.return_metadata:
            return x_tensor, y_tensor
        metadata_tensor = torch.tensor(context_metadata(x).squeeze(0), dtype=torch.float32)
        return x_tensor, metadata_tensor, y_tensor


class VariableContextTimeSeriesDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data,
        max_context_window,
        vocab_size,
        min_context_window=30,
        preferred_context_windows=None,
        seed=42,
        return_metadata=True,
        return_attention_mask=True,
        pad_token_id=None,
        digitizer=None,
    ):
        self.data = np.asarray(data, dtype=np.float32)
        self.max_context_window = int(max_context_window)
        self.min_context_window = int(min_context_window)
        self.vocab_size = int(vocab_size)
        self.pad_token_id = int(self.vocab_size if pad_token_id is None else pad_token_id)
        self.return_metadata = return_metadata
        self.return_attention_mask = return_attention_mask
        self.preferred_context_windows = preferred_context_windows
        self.seed = int(seed)
        self.n_episodes, self.episode_length = self.data.shape
        if self.min_context_window < 2:
            raise ValueError("min_context_window must be at least 2.")
        if self.min_context_window > self.max_context_window:
            raise ValueError("min_context_window cannot exceed max_context_window.")
        if self.episode_length <= self.min_context_window:
            raise ValueError("episode_length must be greater than min_context_window.")
        self.samples_per_episode = self.episode_length - self.min_context_window
        self.normalizer = WindowNormalizer()
        self.digitizer = digitizer if digitizer is not None else UniformDigitizer(vocab_size)

    def __len__(self):
        return self.n_episodes * self.samples_per_episode

    def __getitem__(self, idx):
        episode_idx = idx // self.samples_per_episode
        min_target_pos = self.min_context_window
        target_pos = min_target_pos + (idx % self.samples_per_episode)
        max_available_context = min(self.max_context_window, target_pos)
        rng = np.random.default_rng(self.seed + int(idx))
        context_len = sample_context_length(
            rng,
            self.min_context_window,
            max_available_context,
            preferred_context_windows=self.preferred_context_windows,
        )

        start = target_pos - context_len
        x = self.data[episode_idx, start:target_pos]
        y = self.data[episode_idx, target_pos]
        x_norm, par = self.normalizer.normalize(x)
        y_norm, _ = self.normalizer.normalize(y, par)
        x_dig = self.digitizer.digitize_np(x_norm)
        y_dig = self.digitizer.digitize_np(y_norm)

        padded = np.full(self.max_context_window, self.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros(self.max_context_window, dtype=np.float32)
        padded[-context_len:] = x_dig
        attention_mask[-context_len:] = 1.0

        outputs = [
            torch.tensor(padded, dtype=torch.long),
        ]
        if self.return_metadata:
            metadata = context_metadata(
                x,
                context_length=context_len,
                max_context_window=self.max_context_window,
            ).squeeze(0)
            outputs.append(torch.tensor(metadata, dtype=torch.float32))
        if self.return_attention_mask:
            outputs.append(torch.tensor(attention_mask, dtype=torch.float32))
        outputs.append(torch.tensor(y_dig, dtype=torch.long).squeeze())
        return tuple(outputs)


class ChunkTokenDataset(torch.utils.data.Dataset):
    """
    (context chunk tokens, next chunk token) pairs for training a ChunkTransformer.

    Every episode is cut into chunks at every possible starting offset (so each
    point can be a chunk boundary), each chunk is mapped to its nearest token in
    the library, and windows of context_chunks + 1 consecutive tokens are taken:
    the first context_chunks are the input, the last one is the target.
    """

    def __init__(self, episodes, library, context_chunks):
        from .chunking import chunk_episodes, nearest

        size = library.shape[1]
        windows = []
        for offset in range(size - 1):
            tokens = nearest(chunk_episodes(episodes[:, offset:], size), library).reshape(len(episodes), -1)
            windows.append(np.lib.stride_tricks.sliding_window_view(tokens, context_chunks + 1, axis=1).reshape(-1, context_chunks + 1))
        windows = torch.tensor(np.concatenate(windows), dtype=torch.long)
        self.x, self.y = windows[:, :-1], windows[:, -1]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
