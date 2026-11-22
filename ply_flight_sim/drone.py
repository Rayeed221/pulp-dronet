"""Simple quadrotor-like kinematic drone: velocity commands with lag + accel limit."""

from __future__ import annotations

import numpy as np


class Drone:
    def __init__(self, pos, yaw=0.0, radius=0.25, tau=0.25, max_acc=3.0, max_yaw_rate=1.6):
        self.pos = np.asarray(pos, float).copy()
        self.vel = np.zeros(3)
        self.yaw = float(yaw)
        self.yaw_rate = 0.0
        self.pitch = 0.0          # camera gimbal pitch (rad), manual only
        self.radius = radius
        self.tau, self.max_acc, self.max_yaw_rate = tau, max_acc, max_yaw_rate
        self.path = [self.pos.copy()]
        self.distance = 0.0

    def forward_vec(self):
        return np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])

    def body_to_world(self, vb):
        """vb = (forward, left, up) in the body frame."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([c * vb[0] - s * vb[1], s * vb[0] + c * vb[1], vb[2]])

    def step(self, cmd_body_vel, cmd_yaw_rate, dt, scene):
        """Advance one step.  Returns True if this step produced a collision."""
        v_des = self.body_to_world(cmd_body_vel)
        acc = (v_des - self.vel) / self.tau
        n = np.linalg.norm(acc)
        if n > self.max_acc:
            acc *= self.max_acc / n
        self.vel += acc * dt
        wz = np.clip(cmd_yaw_rate, -self.max_yaw_rate, self.max_yaw_rate)
        self.yaw_rate += (wz - self.yaw_rate) * min(1.0, dt / 0.15)
        self.yaw = (self.yaw + self.yaw_rate * dt + np.pi) % (2 * np.pi) - np.pi

        new = self.pos + self.vel * dt
        d, n = scene.nearest(new)
        collided = d < self.radius
        if collided:
            # contact: slide along the surface (drop the velocity component pushing
            # into it) and push the drone back out to its radius
            vn = self.vel @ n
            if vn < 0:
                self.vel -= vn * n
            new = new + n * (self.radius - d)
            if scene.clearance(new) < self.radius - 0.02:   # wedged in a crevice: stay put
                new = self.pos
                self.vel[:] = 0.0
        self.distance += np.linalg.norm(new - self.pos)
        self.pos = new
        self.path.append(self.pos.copy())
        return collided
