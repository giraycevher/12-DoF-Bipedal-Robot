"""
scenes/textures.py
==================
Procedural, tileable textures (numpy + Pillow) for the greenhouse scene.

All noise comes from `spectral_noise`: random phases with a power-law
amplitude spectrum |F(k)| ~ k^-beta, transformed back with an inverse FFT.
Because the FFT basis is periodic, every texture tiles seamlessly, which
matters for floors that repeat every metre. beta ~ 0.5 gives fine grain,
beta ~ 2 gives smooth stains and waves.
"""

import math
import os

import numpy as np
from PIL import Image


def spectral_noise(n, beta, rng, m=None, kmin=1.0, kmax=None, aniso=(1.0, 1.0)):
    """Zero-mean, unit-std periodic noise of shape (n, m)."""
    m = n if m is None else m
    ky = np.fft.fftfreq(n) * n
    kx = np.fft.fftfreq(m) * m
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    k = np.sqrt((KX * aniso[0]) ** 2 + (KY * aniso[1]) ** 2)
    amp = np.where(k >= kmin, np.maximum(k, 1e-9) ** (-beta), 0.0)
    if kmax is not None:
        amp = np.where(k <= kmax, amp, 0.0)
    phase = rng.uniform(0, 2 * math.pi, (n, m))
    img = np.real(np.fft.ifft2(amp * np.exp(1j * phase)))
    img -= img.mean()
    return img / max(img.std(), 1e-12)


def save(rgb, path):
    rgb = np.clip(rgb, 0.0, 1.0)
    Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(path)
    return path


def _spots(n, rng, count, radius_px, m=None):
    """Mask (0..1) with `count` soft round spots (periodic)."""
    m = n if m is None else m
    mask = np.zeros((n, m))
    yy, xx = np.mgrid[0:n, 0:m]
    for _ in range(count):
        cy, cx = rng.uniform(0, n), rng.uniform(0, m)
        r = radius_px * rng.uniform(0.5, 1.4)
        dy = np.minimum(np.abs(yy - cy), n - np.abs(yy - cy))
        dx = np.minimum(np.abs(xx - cx), m - np.abs(xx - cx))
        mask = np.maximum(mask, np.clip(1.0 - np.sqrt(dx ** 2 + dy ** 2) / r, 0, 1))
    return mask


def concrete(path, rng, n=1024, joint=True):
    """Broom-finished concrete slab with aggregate, stains and a saw joint."""
    base = np.array([0.60, 0.59, 0.56])
    g = (0.05 * spectral_noise(n, 1.8, rng)            # large tone variation
         + 0.030 * spectral_noise(n, 0.9, rng)        # mottling
         + 0.035 * spectral_noise(n, 0.2, rng, kmin=180))   # fine grain
    broom = 0.018 * spectral_noise(n, 0.4, rng, aniso=(0.08, 1.0), kmin=40)
    stain = np.clip(spectral_noise(n, 2.4, rng) - 0.8, 0, None) * 0.08
    speck = (spectral_noise(n, 0.0, rng, kmin=300) > 2.4) * 0.10 \
        - (spectral_noise(n, 0.0, rng, kmin=300) > 2.6) * 0.12
    lum = 1.0 + g + broom - stain + speck
    rgb = base[None, None, :] * lum[..., None]
    if joint:                                          # saw-cut joint at the tile edge
        w = max(2, n // 300)
        rgb[:w, :, :] *= 0.45
        rgb[:, :w, :] *= 0.45
        rgb[w:2 * w, :, :] *= 0.8
        rgb[:, w:2 * w, :] *= 0.8
    return save(rgb, path)


def ground_cloth(path, rng, n=1024):
    """White woven polypropylene ground cover, slightly dirty."""
    yy, xx = np.mgrid[0:n, 0:n]
    period = n / 160.0                                  # 160 tapes per tile
    weave = 0.5 + 0.5 * np.sign(np.sin(2 * math.pi * xx / period)) \
        * np.sign(np.sin(2 * math.pi * yy / period))
    tape = 0.04 * np.sin(2 * math.pi * xx / period) ** 2 + 0.04 * weave
    dirt = np.clip(0.5 + 0.5 * spectral_noise(n, 1.9, rng), 0, 1)
    lum = 0.86 - tape - 0.10 * dirt ** 2 + 0.02 * spectral_noise(n, 0.5, rng)
    soil = np.array([0.55, 0.47, 0.38])
    white = np.array([0.90, 0.90, 0.88])
    mix = np.clip(dirt - 0.55, 0, 1)[..., None] * 0.6
    rgb = (white * (1 - mix) + soil * mix) * lum[..., None] / 0.86
    # a dark guide stripe every tile (they are woven into real ground cloth)
    rgb[:, n // 2 - n // 220:n // 2 + n // 220, :] *= 0.35
    return save(rgb, path)


def mulch_film(path, rng, n=1024):
    """White-on-black plastic mulch film: wrinkles, sheen and soil splashes."""
    wr = (0.06 * spectral_noise(n, 1.6, rng, aniso=(1.0, 0.25))
          + 0.03 * spectral_noise(n, 1.0, rng, aniso=(1.0, 0.4)))
    splash = np.clip(spectral_noise(n, 1.4, rng) - 1.1, 0, None)
    lum = 0.90 + wr
    rgb = np.array([0.93, 0.94, 0.92])[None, None, :] * lum[..., None]
    soil = np.array([0.40, 0.31, 0.22])
    a = np.clip(splash * 0.8, 0, 0.7)[..., None]
    rgb = rgb * (1 - a) + soil * a
    return save(rgb, path)


def soil(path, rng, n=512):
    lum = 1.0 + 0.18 * spectral_noise(n, 1.2, rng) + 0.10 * spectral_noise(n, 0.3, rng)
    clumps = _spots(n, rng, 160, n / 120) * 0.25
    pebbles = _spots(n, rng, 70, n / 200)
    rgb = np.array([0.30, 0.22, 0.15])[None, None, :] * (lum - clumps)[..., None]
    rgb = rgb * (1 - pebbles[..., None] * 0.7) + pebbles[..., None] * 0.7 * \
        np.array([0.62, 0.58, 0.52])
    return save(rgb, path)


def leaf(path, rng, w=256, h=512):
    """Tomato leaflet, u across (x), v along the blade (y, base at 0)."""
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx + 0.5) / w * 2 - 1                  # -1 .. 1 across
    v = (yy + 0.5) / h                          # 0 base .. 1 tip
    base = np.array([0.18, 0.40, 0.11])
    edge = np.array([0.24, 0.47, 0.14])
    col = base * (1 - 0.4 * np.abs(u)[..., None]) + edge * 0.4 * np.abs(u)[..., None]
    mott = 0.08 * spectral_noise(h, 1.3, rng, m=w) + 0.04 * spectral_noise(h, 0.4, rng, m=w)
    col = col * (1 + mott[..., None])
    # midrib
    mid = np.exp(-(u / (0.035 * (1.1 - v))) ** 2)
    # lateral veins: lines leaving the midrib toward the tip at ~50 deg
    vein = np.zeros_like(u)
    for k in range(9):
        v0 = 0.06 + 0.10 * k
        line = v - (v0 + 0.55 * np.abs(u))
        vein = np.maximum(vein, np.exp(-(line / 0.008) ** 2) * (np.abs(u) < 0.9))
    light = np.array([0.52, 0.66, 0.36])
    a = np.clip(mid * 0.9 + vein * 0.45, 0, 1)[..., None]
    col = col * (1 - a) + light * a
    return save(col, path)


def stem(path, rng, w=128, h=256):
    hair = (spectral_noise(h, 0.0, rng, m=w, kmin=60) > 1.8) * 0.18
    lum = 1 + 0.10 * spectral_noise(h, 0.8, rng, m=w, aniso=(1.0, 0.2)) + hair
    rgb = np.array([0.30, 0.45, 0.18])[None, None, :] * lum[..., None]
    return save(rgb, path)


def tomato(path, rng, ripe, w=256, h=256):
    """ripe: 0 green .. 1 red. v = 0 at the stem end."""
    yy, xx = np.mgrid[0:h, 0:w]
    v = (yy + 0.5) / h
    green = np.array([0.42, 0.60, 0.20])
    orange = np.array([0.92, 0.42, 0.10])
    red = np.array([0.72, 0.06, 0.04])
    if ripe < 0.5:
        c = green * (1 - 2 * ripe) + orange * 2 * ripe
    else:
        c = orange * (2 - 2 * ripe) + red * (2 * ripe - 1)
    # shoulders stay greener/yellower near the stem end
    shoulder = np.exp(-(v / 0.22) ** 2)[..., None] * (1 - ripe) * 0.6
    col = c[None, None, :] * (1 - shoulder) + np.array([0.50, 0.62, 0.22]) * shoulder
    stripes = 0.05 * np.sin(2 * math.pi * 10 * (xx / w)) * (ripe < 0.3)
    lum = 1 + 0.05 * spectral_noise(h, 1.0, rng, m=w) + stripes
    return save(col * lum[..., None], path)


def grass(path, rng, n=1024):
    blades = spectral_noise(n, 0.3, rng, aniso=(1.0, 0.15), kmin=30)
    patches = spectral_noise(n, 1.8, rng)
    g1 = np.array([0.22, 0.38, 0.12])
    g2 = np.array([0.45, 0.48, 0.20])
    a = np.clip(0.5 + 0.35 * patches, 0, 1)[..., None]
    rgb = g1 * (1 - a) + g2 * a
    rgb = rgb * (1 + 0.22 * blades)[..., None]
    return save(rgb, path)


def galvanized(path, rng, n=256):
    spang = spectral_noise(n, 0.9, rng)
    q = np.floor((spang - spang.min()) * 2.5) / 6.0           # crystalline patches
    lum = 0.70 + 0.05 * q + 0.03 * spectral_noise(n, 0.3, rng)
    rgb = np.array([0.95, 0.97, 1.0])[None, None, :] * lum[..., None]
    return save(rgb, path)


def sticky_trap(path, rng, w=256, h=384):
    """Yellow glue card with a printed grid and caught insects."""
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.ones((h, w, 3)) * np.array([0.98, 0.86, 0.05])
    grid = ((xx % 32) < 2) | ((yy % 32) < 2)
    rgb[grid] *= 0.75
    bugs = _spots(h, rng, 70, 2.5, m=w)
    rgb = rgb * (1 - 0.9 * bugs[..., None])
    rgb[:, :6] *= 0.6
    rgb[:, -6:] *= 0.6
    return save(rgb, path)


def crate(path, rng, color, n=256):
    lum = 1 + 0.04 * spectral_noise(n, 0.8, rng)
    rgb = np.asarray(color)[None, None, :] * lum[..., None]
    return save(rgb, path)


def wood(path, rng, w=256, h=1024):
    yy, xx = np.mgrid[0:h, 0:w]
    warp = 6.0 * spectral_noise(h, 2.0, rng, m=w)
    rings = np.sin(2 * math.pi * (xx + warp) / 18.0) ** 2
    lum = 0.85 + 0.12 * rings + 0.05 * spectral_noise(h, 0.6, rng, m=w, aniso=(1, 0.1))
    rgb = np.array([0.66, 0.50, 0.32])[None, None, :] * lum[..., None]
    return save(rgb, path)


def sky_cube(folder, rng, n=512, sun_dir=(0.45, -0.35, 0.82)):
    """Six skybox faces: horizon-to-zenith gradient, soft clouds, sun glow.
    Returns a dict face -> path for MuJoCo's fileright/.../filedown."""
    sun = np.asarray(sun_dir, float)
    sun /= np.linalg.norm(sun)
    clouds = spectral_noise(1024, 1.7, rng)
    paths = {}
    a = np.linspace(-1, 1, n)
    A, B = np.meshgrid(a, -a)                           # image x right, y up
    # MuJoCo skybox faces follow the OpenGL cube map convention
    faces = {
        "right": lambda x, y: (np.ones_like(x), -y, -x),
        "left": lambda x, y: (-np.ones_like(x), -y, x),
        "up": lambda x, y: (x, np.ones_like(x), y),
        "down": lambda x, y: (x, -np.ones_like(x), -y),
        "front": lambda x, y: (x, -y, np.ones_like(x)),
        "back": lambda x, y: (-x, -y, -np.ones_like(x)),
    }
    for name, fn in faces.items():
        dx, dy, dz = fn(A, -B)
        d = np.stack([dx, dy, dz], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        # MuJoCo rotates the cube so that model +Z is "up" (cube +Y)
        up = d[..., 1]
        el = np.clip(up, -1, 1)
        zen = np.array([0.30, 0.52, 0.85])
        hor = np.array([0.80, 0.86, 0.92])
        gnd = np.array([0.45, 0.47, 0.42])
        t = np.clip(el, 0, 1) ** 0.6
        col = hor * (1 - t[..., None]) + zen * t[..., None]
        col = np.where(el[..., None] < 0, hor * 0.5 + gnd * 0.5, col)
        # clouds projected on a plane above the camera
        with np.errstate(divide="ignore", invalid="ignore"):
            px = d[..., 0] / np.maximum(up, 0.05)
            pz = d[..., 2] / np.maximum(up, 0.05)
        ix = ((px * 140) % 1024).astype(int)
        iz = ((pz * 140) % 1024).astype(int)
        c = np.clip(clouds[iz, ix] * 0.6 - 0.1, 0, 1) * np.clip(el * 4, 0, 1)
        col = col * (1 - c[..., None] * 0.8) + np.array([0.97, 0.97, 0.98]) * c[..., None] * 0.8
        sd = d[..., [0, 2, 1]] @ sun                     # cube y = model z
        col += np.array([1.0, 0.92, 0.75]) * (np.clip(sd, 0, 1) ** 60 * 0.8)[..., None]
        paths[name] = save(col, os.path.join(folder, f"sky_{name}.png"))
    return paths
