"""
Generate compliant-hinge URDF variants with a chosen number of passive hinges per leg.

The baseline (genesis/.../ttt_chassis_hinge.urdf) splits each lower limb (shank) into
5 cylinder segments joined by 4 passive revolute hinges (kb1..kb4). Here we regenerate
that segment chain for an arbitrary hinge count N (per leg) while holding the TOTAL shank
length and TOTAL shank mass constant, so the only thing that changes is how finely the
same limb is articulated:

    N hinges  ->  N+1 segments,  seg_len = L_total/(N+1),  seg_mass = M_total/(N+1)

Everything outside the shank (base, hip a/h links+motors, feet, chassis) is copied verbatim
from the baseline, so N=4 reproduces the baseline exactly (modulo float formatting).

Usage:
  python gen_hinge_urdf.py            # writes ttt_chassis_hinge_h{1..8}.urdf
  python gen_hinge_urdf.py 2 4 8      # only those counts
Output: genesis/assets/urdf/ttt_chassis/urdf/ttt_chassis_hinge_h{N}.urdf
"""
import os, sys, re

HERE = os.path.dirname(os.path.abspath(__file__))
URDF_DIR = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..', '..', 'genesis', 'assets', 'urdf', 'ttt_chassis', 'urdf'))
BASE = os.path.join(URDF_DIR, 'ttt_chassis_hinge.urdf')

L_TOTAL = 0.046 * 5     # 0.230 m  (baseline: 5 segments of 0.046)
M_TOTAL = 0.08 * 5      # 0.400 kg (baseline: 5 segments of 0.08)
RADIUS = 0.032
LEGS = [('fl', +1), ('rl', +1), ('rr', -1), ('fr', -1)]   # sign of +y limb extension


def seg_inertia(m, seg_len):
    """Solid cylinder, length along its own y axis. Returns (iperp, iaxis)."""
    iaxis = 0.5 * m * RADIUS ** 2                              # about the length (y) axis
    iperp = (1.0 / 12.0) * m * (3 * RADIUS ** 2 + seg_len ** 2)
    return iperp, iaxis


def link_block(leg, i, sign, seg_len, m):
    half = sign * seg_len / 2.0
    iperp, iaxis = seg_inertia(m, seg_len)
    return f'''  <link name="{leg}_k{i}">
    <inertial>
      <origin xyz="0 {half:.6g} 0" rpy="0 0 0" />
      <mass value="{m:.6g}" />
      <inertia ixx="{iperp:.6e}" ixy="0" ixz="0" iyy="{iaxis:.6e}" iyz="0" izz="{iperp:.6e}" />
    </inertial>
    <visual>
      <origin xyz="0 {half:.6g} 0" rpy="1.57 0 0" />
      <geometry>
        <cylinder length="{seg_len:.6g}" radius="{RADIUS}" />
      </geometry>
      <material name="black" />
    </visual>
    <collision>
      <origin xyz="0 {half:.6g} 0" rpy="1.57 0 0" />
      <geometry>
        <cylinder length="{seg_len:.6g}" radius="{RADIUS}" />
      </geometry>
    </collision>
  </link>
'''


def hinge_block(leg, i, sign, seg_len):
    off = sign * seg_len
    return f'''  <joint name="{leg}_kb{i}_joint" type="revolute">
    <origin xyz="0 {off:.6g} 0" rpy="0 0 0" />
    <parent link="{leg}_k{i}" />
    <child link="{leg}_k{i+1}" />
    <axis xyz="1 0 0" />
    <limit lower="-0.6" upper="0.6" effort="1000" velocity="100" />
    <dynamics damping="0.15" friction="0.0" />
  </joint>
'''


def build(n_hinges):
    nseg = n_hinges + 1
    seg_len = L_TOTAL / nseg
    seg_mass = M_TOTAL / nseg
    text = open(BASE).read()

    # everything before the first shank segment is shared structure (base/hip/feet/chassis)
    head = text.split('  <link name="fl_k1">')[0]
    # retarget the foot joints (parent = last segment; offset = one segment length)
    head = head.replace('xyz="0 0.046 0"', f'xyz="0 {seg_len:.6g} 0"')
    head = head.replace('xyz="0 -0.046 0"', f'xyz="0 -{seg_len:.6g} 0"')
    head = re.sub(r'_k5"', f'_k{nseg}"', head)                 # foot parents fl_k5 -> fl_k{nseg}

    body = []
    for leg, sign in LEGS:
        for i in range(1, nseg + 1):
            body.append(link_block(leg, i, sign, seg_len, seg_mass))
        for i in range(1, n_hinges + 1):
            body.append(hinge_block(leg, i, sign, seg_len))
    return head + ''.join(body) + '</robot>\n'


def main():
    counts = [int(x) for x in sys.argv[1:]] or list(range(1, 9))
    for n in counts:
        out = os.path.join(URDF_DIR, f'ttt_chassis_hinge_h{n}.urdf')
        open(out, 'w').write(build(n))
        print(f'wrote {out}  ({n} hinges/leg, {n+1} seg, seg_len={L_TOTAL/(n+1):.4f}, '
              f'seg_mass={M_TOTAL/(n+1):.4f})', flush=True)


if __name__ == '__main__':
    main()
