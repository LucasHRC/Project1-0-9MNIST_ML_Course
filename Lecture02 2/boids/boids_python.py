from __future__ import annotations
from typing import NamedTuple
from matplotlib.animation import FuncAnimation

import math
import matplotlib.pyplot as plt
import numpy as np
import random


class vec2(NamedTuple):
    x: float
    y: float

    def __repr__(self) -> str:
        return f"vec2({self.x}, {self.y})"

    def __add__(self, other: vec2 | float) -> vec2:
        if isinstance(other, vec2):
            return vec2(self.x + other.x, self.y + other.y)
        return vec2(self.x + other, self.y + other)

    def __sub__(self, other: vec2 | float) -> vec2:
        if isinstance(other, vec2):
            return vec2(self.x - other.x, self.y - other.y)
        return vec2(self.x - other, self.y - other)

    def __mul__(self, other: vec2 | float) -> vec2:
        if isinstance(other, vec2):
            return vec2(self.x * other.x, self.y * other.y)
        return vec2(self.x * other, self.y * other)

    def __truediv__(self, other: vec2 | float) -> vec2:
        if isinstance(other, vec2):
            return vec2(self.x / other.x, self.y / other.y)
        return vec2(self.x / other, self.y / other)

    @property
    def length(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def normalized(self) -> vec2:
        return self / max(self.length, 1.0)

    def limited(self, *, maxlength=1.0) -> vec2:
        if self.length > maxlength:
            return self * maxlength / self.length
        return self


class Size(NamedTuple):
    width: int
    height: int


class Boid:
    def __init__(self, pos: vec2, vel: vec2, rad: float, *, max_vel: float, max_acc: float, size: Size) -> None:
        self.pos = pos
        self.vel = vel
        self.acc = vec2(0.0, 0.0)
        self.rad = rad
        self.max_vel = max_vel
        self.max_acc = max_acc
        self.size = size

    def __repr__(self) -> str:
        return f"Boid({self.pos}, {self.vel}, {self.acc})"

    def seek(self, target: vec2) -> vec2:
        desired = (target - self.pos).normalized * self.max_vel
        steer = (desired - self.vel).limited(maxlength=self.max_acc)
        return steer

    def wrap(self) -> None:
        x, y = self.pos
        w, h = self.size
        self.pos = vec2((x + w) % w, (y + h) % h)

    def separate(self, boids: list[Boid]) -> vec2:
        diffs = map(lambda other: self.pos - other.pos, boids)
        steer = sum(map(lambda diff: diff.normalized / diff.length, diffs), start=vec2(0, 0)) / len(boids)
        steer = steer.normalized * self.max_vel
        return (steer - self.vel).limited(maxlength=self.max_acc)

    def align(self, boids: list[Boid]) -> vec2:
        desired = sum(map(lambda other: other.vel, boids), start=vec2(0, 0)) / len(boids)
        desired = desired.normalized * self.max_vel
        return (desired - self.vel).limited(maxlength=self.max_acc)

    def cohesion(self, boids: list[Boid]) -> vec2:
        target = sum(map(lambda other: other.pos, boids), start=vec2(0, 0)) / len(boids)
        return self.seek(target)

    def flock(self, boids: list[Boid]) -> None:
        boids = list(filter(lambda other: 0 < (self.pos - other.pos).length < self.rad, boids))
        if len(boids):
            sep = self.separate(boids) * 1.5
            ali = self.align(boids) * 1.0
            coh = self.cohesion(boids) * 1.0
            self.acc += sep + ali + coh

    def update(self) -> None:
        self.vel = (self.vel + self.acc).limited(maxlength=self.max_vel)
        self.pos = self.pos + self.vel
        self.acc = vec2(0, 0)

    def run(self, boids: list[Boid]) -> None:
        self.flock(boids)
        self.update()
        self.wrap()


class Flock:
    def __init__(self, count: int, size: Size):
        self.size = size
        self.boids = []
        for _ in range(count):
            angle = random.uniform(0, 2 * math.pi)
            pos = vec2(self.size.width / 2, self.size.height / 2)
            vel = vec2(math.cos(angle), math.sin(angle))
            boid = Boid(pos, vel, 15.0, max_vel=2.0, max_acc=0.03, size=size)
            self.boids.append(boid)

    def run(self):
        for boid in self.boids:
            boid.run(self.boids)


if __name__ == "__main__":
    n = 200
    flock = Flock(n, Size(width=800, height=800))
    P = np.zeros((n, 2))

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=True)
    scatter = ax.scatter(P[:, 0], P[:, 1], s=30, facecolor="red", edgecolor="None", alpha=0.5)

    def update(*args):
        flock.run()
        for i, boid in enumerate(flock.boids):
            P[i] = boid.pos
        scatter.set_offsets(P)

    animation = FuncAnimation(fig, update, interval=10)
    ax.set_xlim(0, 800)
    ax.set_ylim(0, 800)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.show()
