"""
MJCF for the quadcopter + OAK-D Lite.

Physics model: a rigid body with explicit mass/inertia, actuated by one
collective-thrust force and three body torques applied at the CoM site
(the flight controller does the motor mixing / lag internally). Collision
geometry is the frame, arms and prop discs, so prop strikes are detected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..oak.spec import OakSpec


@dataclass
class DroneSpec:
    mass: float = 0.9                       # kg (with OAK-D Lite + companion)
    inertia: tuple = (0.0075, 0.0075, 0.013)
    arm_len: float = 0.16                   # centre to motor (m)  ~ 5" quad, 320 mm wheelbase
    prop_radius: float = 0.065
    max_thrust_to_weight: float = 2.5
    max_torque_rp: float = 0.6              # N m
    max_torque_yaw: float = 0.15
    drag_lin: float = 0.25                  # N per (m/s)
    battery_cells: int = 4                  # LiFePO4 4S
    battery_mah: float = 2200.0
    led: float = 0.6                        # onboard forward LED intensity (0 = off)

    @property
    def max_thrust(self) -> float:
        return self.mass * 9.81 * self.max_thrust_to_weight


def drone_mjcf(d: DroneSpec, oak: OakSpec, pos=(0, 0, 0.12), yaw_deg: float = 0.0) -> str:
    """Return (worldbody_xml, actuator_xml, sensor_xml) snippets."""
    a = d.arm_len / math.sqrt(2)
    yaw = math.radians(yaw_deg)
    quat = f"{math.cos(yaw/2):.6f} 0 0 {math.sin(yaw/2):.6f}"
    mx, my, mz = oak.mount_pos
    p = math.radians(oak.mount_pitch_deg)
    # camera looks along +x of the mount body: xyaxes = (cam x = -y, cam y = +z)
    cam_axes = "0 -1 0 0 0 1"
    arms, props = [], []
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
        arms.append(f'<geom name="arm{i}" type="capsule" fromto="0 0 0 {sx*a:.4f} {sy*a:.4f} 0" '
                    f'size="0.008" rgba="0.15 0.15 0.15 1" mass="0"/>')
        props.append(f'<geom name="prop{i}" type="cylinder" pos="{sx*a:.4f} {sy*a:.4f} 0.02" '
                     f'size="{d.prop_radius} 0.004" rgba="{0.8 if sx>0 else 0.2} 0.3 0.3 0.35" mass="0"/>')
    led = (f'<light name="led" pos="0.12 0 0.03" dir="1 0 -0.15" diffuse="{d.led} {d.led} {d.led*0.95:.2f}" '
           f'specular="0 0 0" cutoff="45" exponent="4" attenuation="1 0.25 0.06" castshadow="false"/>'
           if d.led > 0 else "")
    body = f"""
    <body name="drone" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat}">
      <freejoint name="drone_free"/>
      <inertial pos="0 0 0" mass="{d.mass}" diaginertia="{d.inertia[0]} {d.inertia[1]} {d.inertia[2]}"/>
      <geom name="frame" type="box" size="0.06 0.04 0.02" rgba="0.1 0.1 0.12 1" mass="0"/>
      {''.join(arms)}
      {''.join(props)}
      <geom name="skid_l" type="capsule" fromto="-0.06 0.05 -0.05 0.06 0.05 -0.05" size="0.006" mass="0"/>
      <geom name="skid_r" type="capsule" fromto="-0.06 -0.05 -0.05 0.06 -0.05 -0.05" size="0.006" mass="0"/>
      <site name="cog" pos="0 0 0" size="0.01"/>
      <site name="imu" pos="0 0 0" size="0.005"/>
      <body name="oak" pos="{mx} {my} {mz}" euler="0 {-p:.5f} 0">
        <geom name="oak_case" type="box" size="0.0088 0.0455 0.0135" rgba="0.75 0.75 0.78 1" mass="0"/>
        <camera name="cam_left"  pos="0.0095  {oak.baseline_m/2:.4f} 0" xyaxes="{cam_axes}" fovy="{oak.fovy_deg:.4f}"/>
        <camera name="cam_right" pos="0.0095 {-oak.baseline_m/2:.4f} 0" xyaxes="{cam_axes}" fovy="{oak.fovy_deg:.4f}"/>
        <camera name="cam_rgb"   pos="0.0095 0 0" xyaxes="{cam_axes}" fovy="{oak.rgb_fovy_deg:.4f}"/>
      </body>
      <camera name="chase" pos="-1.2 0 0.45" xyaxes="0 -1 0 0.35 0 1" mode="track"/>
      {led}
    </body>"""
    T, rp, yw = d.max_thrust, d.max_torque_rp, d.max_torque_yaw
    actuators = f"""
    <general name="thrust" site="cog" gear="0 0 1 0 0 0" ctrllimited="true" ctrlrange="0 {T:.3f}"/>
    <general name="tau_x"  site="cog" gear="0 0 0 1 0 0" ctrllimited="true" ctrlrange="{-rp} {rp}"/>
    <general name="tau_y"  site="cog" gear="0 0 0 0 1 0" ctrllimited="true" ctrlrange="{-rp} {rp}"/>
    <general name="tau_z"  site="cog" gear="0 0 0 0 0 1" ctrllimited="true" ctrlrange="{-yw} {yw}"/>"""
    sensors = """
    <accelerometer name="accel" site="imu"/>
    <gyro name="gyro" site="imu"/>"""
    return body, actuators, sensors
