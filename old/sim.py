"""Live, standalone 128x128 Lenia simulator.

    uv run sim.py --list
    uv run sim.py mover
    uv run sim.py mover --m-shift 0.01 --s-scale 1.1 --h-scale 0.9
    uv run sim.py oscillator --save oscillator.gif
"""

import argparse
import json
from itertools import count
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


PRESETS = Path(__file__).parent / "simulation" / "presets.json"


def make_kernel_fft(kernels, radius, size=128):
    y, x = np.mgrid[-size // 2 : size // 2, -size // 2 : size // 2]
    distance = np.hypot(y, x) / radius
    layers = []
    for kernel in kernels:
        d = distance * len(kernel["b"]) / kernel["r"]
        bands = np.asarray(kernel["b"])[np.minimum(d.astype(int), len(kernel["b"]) - 1)]
        ring = (d < len(kernel["b"])) * bands * np.exp(-0.5 * ((d % 1 - 0.5) / 0.15) ** 2)
        layers.append(ring / ring.sum())
    return np.fft.fft2(np.fft.fftshift(np.stack(layers, axis=-1), axes=(0, 1)), axes=(0, 1))


def make_world(parameters, size=128):
    patch = np.asarray(parameters[45:], dtype=np.float32).reshape(32, 32, 3)
    world = np.zeros((size, size, 3), dtype=np.float32)
    start = size // 2 - 16
    world[start : start + 32, start : start + 32] = patch
    return world


def lenia_step(world, last_shift, rule):
    """One complete Lenia update: recenter, convolve, grow, clip, track motion."""
    world = np.roll(world, -last_shift, axis=(0, 1))
    spectrum = np.fft.fft2(world, axes=(0, 1))
    potential = np.fft.ifft2(
        rule["kernel_fft"] * spectrum[:, :, rule["source"]], axes=(0, 1)
    ).real
    growth = (2 * np.exp(-0.5 * ((potential - rule["m"]) / rule["s"]) ** 2) - 1) * rule["h"]
    change = np.zeros_like(world)
    for index, channel in enumerate(rule["target"]):
        change[:, :, channel] += growth[:, :, index]
    next_world = np.clip(world + change / rule["time_scale"], 0, 1).astype(np.float32)
    mass = world.sum()
    center = (next_world.sum(axis=2)[None, :, :] * rule["coordinates"]).sum(axis=(1, 2)) / mass
    shift = (center * rule["radius"]).astype(int)
    return next_world, shift


def make_rule(catalog, parameters):
    kernels = catalog["kernels"]
    radius = catalog["radius"]
    m, s, h = np.asarray(parameters[:45], dtype=np.float32).reshape(3, len(kernels))
    coordinates = np.mgrid[-64:64, -64:64].astype(np.float32) / radius
    return {
        "kernel_fft": make_kernel_fft(kernels, radius),
        "source": [kernel["c0"] for kernel in kernels],
        "target": [kernel["c1"] for kernel in kernels],
        "m": m,
        "s": s,
        "h": h,
        "coordinates": coordinates,
        "radius": radius,
        "time_scale": catalog["time_scale"],
    }


def set_parameters(rule, original, controls):
    rule["m"] = original["m"] + controls["m_shift"]
    rule["s"] = original["s"] * controls["s_scale"]
    rule["h"] = original["h"] * controls["h_scale"]


def run(catalog, name, warmup, steps_per_frame, fps, save, frames, controls):
    parameters = catalog["presets"][name]["parameters"]
    rule = make_rule(catalog, parameters)
    original = {key: rule[key].copy() for key in ("m", "s", "h")}
    set_parameters(rule, original, controls)
    world = make_world(parameters)
    shift = np.zeros(2, dtype=int)
    if warmup:
        print(f"Warming up {warmup} steps...", flush=True)
    for _ in range(warmup):
        world, shift = lenia_step(world, shift, rule)

    fig, ax = plt.subplots()
    image = ax.imshow(world, vmin=0, vmax=1, interpolation="nearest")
    ax.set_axis_off()
    title = ax.set_title("")
    fig.text(0.5, 0.02, "←/→: m    [/]: s    ↓/↑: h", ha="center")

    def show_parameters(step):
        title.set_text(
            f"{name} · step {step}\n"
            f"m {controls['m_shift']:+.3f}   "
            f"s ×{controls['s_scale']:.2f}   h ×{controls['h_scale']:.2f}"
        )

    show_parameters(warmup)

    def on_key(event):
        if event.key == "right":
            controls["m_shift"] += 0.005
        elif event.key == "left":
            controls["m_shift"] -= 0.005
        elif event.key == "]":
            controls["s_scale"] *= 1.05
        elif event.key == "[":
            controls["s_scale"] /= 1.05
        elif event.key == "up":
            controls["h_scale"] *= 1.05
        elif event.key == "down":
            controls["h_scale"] /= 1.05
        set_parameters(rule, original, controls)

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(frame):
        nonlocal world, shift
        for _ in range(steps_per_frame):
            world, shift = lenia_step(world, shift, rule)
        image.set_data(world)
        show_parameters(warmup + (frame + 1) * steps_per_frame)
        return image, title

    animation = FuncAnimation(
        fig, update, frames=range(frames) if save else count(),
        init_func=lambda: (image, title), interval=1000 / fps, cache_frame_data=False,
    )
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        animation.save(save, writer=PillowWriter(fps=fps))
        print(save)
    else:
        plt.show()


def main():
    catalog = json.loads(PRESETS.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", nargs="?", default="mover", choices=catalog["presets"])
    parser.add_argument("--list", action="store_true", help="show saved presets")
    parser.add_argument("--warmup", type=int, default=5000, help="steps before playback")
    parser.add_argument("--speed", type=int, default=5, help="steps per frame")
    parser.add_argument("--fps", type=int, default=20, help="display frames per second")
    parser.add_argument("--m-shift", type=float, default=0.0, help="add to every growth mean m")
    parser.add_argument("--s-scale", type=float, default=1.0, help="multiply every growth width s")
    parser.add_argument("--h-scale", type=float, default=1.0, help="multiply every growth height h")
    parser.add_argument("--save", type=Path, help="save a GIF instead of opening a window")
    parser.add_argument("--frames", type=int, default=120, help="frames when saving a GIF")
    args = parser.parse_args()
    if args.list:
        for name, preset in catalog["presets"].items():
            print(f"{name:18} {preset['description']}")
        return
    controls = {"m_shift": args.m_shift, "s_scale": args.s_scale, "h_scale": args.h_scale}
    run(catalog, args.preset, args.warmup, args.speed, args.fps, args.save, args.frames, controls)


if __name__ == "__main__":
    main()
