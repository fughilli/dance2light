"""Multi-view skeletons for hand_demo: triangulate each joint from both Kinects' 2D detections.

Per camera, the pose service sends each person's joints twice: lifted to 3D through that
Kinect's own depth (its depth camera frame) and as full-resolution colour pixels (u, v, conf).
Here:

  * Each camera's colour projection in its OWN depth frame, P_c (3x4), is fitted from the
    bridge's point cloud and depth->colour map (DLT, as the TV preview does): exact, no room
    fits involved.
  * Camera B's colour projection in camera A's depth frame, P_BA, starts from the rigid room
    fits (+ hand_demo's learnt offset) and is then solved from the people themselves: A's
    depth-lifted torso joints (3D, frame A) against the same joints in B's image (PnP with B's
    own intrinsics). The weak link between the two Kinects is replaced by a direct, continuously
    refreshed estimate.
  * A person seen by both: matched by reprojecting A's joints into B's image; every joint
    confident in both views is triangulated (linear DLT) and kept if it reprojects within
    MAX_REPROJ px in both; others fall back to A's depth (or B's, carried into frame A).
  * A person seen only by B: B's depth skeleton carried into frame A.

Output: skeletons (65 x [x y z conf]) in camera A's depth frame, as hand_demo expects.
"""
import json, math, os, time
import numpy as np
import cv2

CW, CH, DW, DH, HDR = 1920, 1080, 512, 424, 256
PTS_OFF = HDR + CW * CH * 4 + DW * DH * 12
MAP_OFF = PTS_OFF + DW * DH * 16
TORSO = [5, 6, 11, 12, 0, 1, 2, 3, 4, 7, 8, 13, 14]     # joints good for solving B's pose (stable, rigid-ish)
CONF = 0.5
MAX_REPROJ = 25.0         # px: a triangulated joint must reproject within this in both views
MATCH_PX = 90.0           # px: median reprojection of A's joints into B's image to call it the same person


def homog(R, t, s=1.0):
    H = np.eye(4); H[:3, :3] = s * R; H[:3, 3] = t
    return H


def project(P, X):
    h = np.c_[X, np.ones(len(X))] @ P.T
    with np.errstate(all='ignore'):
        return h[:, :2] / h[:, 2:3]


class Proj:
    """A camera's colour projection in its own depth frame, from the bridge shared memory."""

    def __init__(self, path):
        self.path = path; self.m = None; self.P = None; self.err = None; self.t = 0.0

    def fit(self, now):
        if now - self.t < 10.0:
            return
        self.t = now
        try:
            if self.m is None:
                self.m = np.memmap(self.path, np.uint8, 'r')
            pts = np.frombuffer(self.m, np.float32, DW * DH * 4, PTS_OFF).reshape(-1, 4).copy()
            cmap = np.frombuffer(self.m, np.int32, DW * DH, MAP_OFF).copy()
        except (OSError, ValueError):
            self.m = None; return
        ok = (cmap >= 0) & (pts[:, 3] > 0.5) & np.isfinite(pts[:, :3]).all(1) & (pts[:, 2] > 0.3)
        idx = np.flatnonzero(ok)
        if len(idx) < 500:
            return
        idx = np.random.default_rng(int(now) & 0xffff).choice(idx, min(4000, len(idx)), replace=False)
        X = pts[idx, :3].astype(np.float64)
        u = (cmap[idx] % CW).astype(np.float64); v = (cmap[idx] // CW).astype(np.float64)
        mx, sx = X.mean(0), X.std() + 1e-9
        mu, su = np.array([u.mean(), v.mean()]), np.std(np.r_[u, v]) + 1e-9
        Xn = (X - mx) / sx; un = (u - mu[0]) / su; vn = (v - mu[1]) / su
        n = len(X); Xh = np.c_[Xn, np.ones(n)]; Z = np.zeros((n, 4))
        A = np.vstack([np.c_[Xh, Z, -un[:, None] * Xh], np.c_[Z, Xh, -vn[:, None] * Xh]])
        Pn = np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 4)
        Tx = np.eye(4); Tx[:3, :3] /= sx; Tx[:3, 3] = -mx / sx
        Tu = np.array([[su, 0, mu[0]], [0, su, mu[1]], [0, 0, 1]])
        P = Tu @ Pn @ Tx
        if P[2] @ np.r_[X[0], 1] < 0:
            P = -P
        e = np.hypot(*(project(P, X) - np.c_[u, v]).T)
        if np.median(e) < 6:
            self.P = P / np.linalg.norm(P[2, :3]); self.err = float(np.median(e))

    def intrinsics(self):
        """K (and the pose) of P = K [R | t], by RQ decomposition."""
        M = self.P[:, :3]
        K, R = _rq(M)
        D = np.diag(np.sign(np.diag(K))); K = K @ D; R = D @ R
        t = np.linalg.solve(K, self.P[:, 3])
        if np.linalg.det(R) < 0:
            R = -R; t = -t
        return K / K[2, 2], R, t


def _rq(M):
    Q, R = np.linalg.qr(np.flipud(M).T)
    R = np.flipud(R.T); Q = Q.T
    return R[:, ::-1], Q[::-1, :]


class MultiView:
    def __init__(self, shm, primary='A', other='B', fixed=None):
        """fixed: a JSON file with H (4x4, B depth -> A depth) from rec/fit_hba.py. When it exists it
        is used as is: the live Kabsch / PnP re-solves are off (they learnt only from people they
        had already matched, with the transform they were solving, and drifted: 8 deg / 25 cm)."""
        self.a, self.b = primary, other
        self.H_fixed = None
        if fixed and os.path.exists(fixed):
            self.H_fixed = np.array(json.load(open(fixed))['H'], float).reshape(4, 4)
        self.proj = {c: Proj(shm % c) for c in (primary, other)}
        self.P_BA = None           # B's colour projection in A's depth frame (solved from people)
        self.H_solved = None       # B depth -> A depth, from matched people's 3D joints (Kabsch)
        self.pairs3 = []           # (joint in B's frame, same joint in A's frame)
        self.pairs = []            # (X in A's frame, uv in B's image)
        self.t_solve = 0.0
        self.stats = dict(tri=0, fallback=0, matched=0, solo_b=0, pnp_err=None, pnp_n=0,
                          H='fixed' if self.H_fixed is not None else 'live')
        if self.H_fixed is not None:
            self.H_solved = self.H_fixed

    def H_BA(self, T_rigid, off):
        """B depth frame -> A depth frame (4x4): from the people-solved camera pose once there is
        one (B's colour camera in B's frame, from its own projection, and in A's frame, from the
        PnP), else from the room fits + the learnt offset."""
        if self.H_solved is not None:
            return self.H_solved
        Ra, ta, sa = T_rigid[self.a]; Rb, tb, sb = T_rigid[self.b]
        H = np.linalg.inv(homog(Ra, ta, sa)) @ homog(Rb, tb, sb)
        H[:3, 3] += off
        return H

    def update(self, now, T_rigid, off):
        for p in self.proj.values():
            p.fit(now)
        pa, pb = self.proj[self.a], self.proj[self.b]
        if pb.P is None:
            return
        if self.H_fixed is not None:               # B's projection, consistent with the fixed transform
            self.P_BA = pb.P @ np.linalg.inv(self.H_fixed)
            return
        if self.P_BA is None:                      # start from the room fits
            self.P_BA = pb.P @ np.linalg.inv(self.H_BA(T_rigid, off))
        if now - self.t_solve > 3.0 and len(self.pairs3) >= 60:
            Xb = np.array([p[0] for p in self.pairs3[-1500:]]); Xa = np.array([p[1] for p in self.pairs3[-1500:]])
            w = np.ones(len(Xb))
            for _ in range(8):                                   # robust rigid fit (Huber-like reweighting)
                W = w / w.sum(); mb, ma = W @ Xb, W @ Xa
                U, S_, Vt = np.linalg.svd(((Xa - ma) * W[:, None]).T @ (Xb - mb))
                Dg = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ Dg @ Vt; t = ma - R @ mb
                r = np.linalg.norm(Xb @ R.T + t - Xa, axis=1)
                c = max(np.median(r) * 2, 0.05); w = 1 / np.maximum(r / c, 1)
            if np.median(r) < 0.12:
                H = np.eye(4); H[:3, :3] = R; H[:3, 3] = t
                self.H_solved = H; self.stats['h3d_err'] = round(float(np.median(r)), 3); self.stats['h3d_n'] = int(len(Xb))
        if now - self.t_solve > 3.0 and len(self.pairs) >= 80:
            self.t_solve = now
            X = np.array([p[0] for p in self.pairs[-1500:]]); uv = np.array([p[1] for p in self.pairs[-1500:]])
            K, _, _ = pb.intrinsics()
            ok, rv, tv, inl = cv2.solvePnPRansac(X, uv, K, None, reprojectionError=12.0, iterationsCount=500,
                                                 flags=cv2.SOLVEPNP_EPNP)
            if ok and inl is not None and len(inl) >= 40:
                ii = inl.ravel()
                cv2.solvePnPRefineLM(X[ii], uv[ii], K, None, rv, tv)
                R = cv2.Rodrigues(rv)[0]
                P = K @ np.c_[R, tv.ravel()]
                e = np.hypot(*(project(P, X[ii]) - uv[ii]).T)
                if np.median(e) < 10:
                    self.P_BA = P

                    self.stats['pnp_err'] = round(float(np.median(e)), 1); self.stats['pnp_n'] = int(len(ii))

    def fuse(self, A_list, B_list, T_rigid, off):
        """A_list / B_list: [(J (65,4) in own depth frame, U (65,3) colour px + conf or None)].
        Returns skeletons in A's depth frame."""
        pa = self.proj[self.a].P
        HBA = self.H_BA(T_rigid, off)
        out = [J.copy() for J, _ in A_list]
        self.src = ['A'] * len(out)              # where each output skeleton came from (for dedup)
        if pa is None or self.P_BA is None:
            for J, _ in B_list:
                out.append(self._carry(J, HBA)); self.src.append('B')
            return out
        used = set()
        for Jb, Ub in B_list:
            best = None
            if Ub is not None:
                for i, (Ja, Ua) in enumerate(A_list):
                    if i in used:
                        continue
                    m = (Ja[:, 3] >= CONF) & (Ja[:, 2] > 0.3) & (Ub[:, 2] >= CONF) & (Ub[:, 0] >= 0)
                    if m.sum() < 4:
                        continue
                    e = np.median(np.hypot(*(project(self.P_BA, Ja[m, :3]) - Ub[m, :2]).T))
                    if e < MATCH_PX and (best is None or e < best[0]):
                        best = (e, i)
            errs = []
            if Ub is not None:
                for Ja, Ua in A_list:
                    m = (Ja[:, 3] >= CONF) & (Ja[:, 2] > 0.3) & (Ub[:, 2] >= CONF) & (Ub[:, 0] >= 0)
                    errs.append(round(float(np.median(np.hypot(*(project(self.P_BA, Ja[m, :3]) - Ub[m, :2]).T))), 0) if m.sum() >= 4 else ('n%d' % m.sum()))
            self.stats['last'] = dict(nA=len(A_list), nB=len(B_list), errs=errs)
            if best is None:
                out.append(self._carry(Jb, HBA)); self.stats['solo_b'] += 1; self.src.append('B')
                continue
            i = best[1]; used.add(i); self.stats['matched'] += 1
            Ja, Ua = A_list[i]
            # learning pairs for B's pose: A's depth-lifted stable joints vs B's pixels
            for j in TORSO:
                if Ja[j, 3] >= 0.6 and Ja[j, 2] > 0.3 and Ub[j, 2] >= 0.6 and Ub[j, 0] >= 0:
                    self.pairs.append((Ja[j, :3].copy(), Ub[j, :2].copy()))
                if Ja[j, 3] >= 0.6 and Ja[j, 2] > 0.3 and Jb[j, 3] >= 0.6 and Jb[j, 2] > 0.3:
                    self.pairs3.append((Jb[j, :3].copy(), Ja[j, :3].copy()))
            if len(self.pairs3) > 3000:
                del self.pairs3[:1000]
            if len(self.pairs) > 3000:
                del self.pairs[:1000]
            out[i] = self._triangulate(Ja, Ua, Jb, Ub, HBA); self.src[i] = 'AB'
        return out

    def _carry(self, J, HBA):
        o = J.copy()
        o[:, :3] = (np.c_[J[:, :3], np.ones(len(J))] @ HBA.T)[:, :3]
        o[(J[:, 3] <= 0) | (J[:, 2] <= 0.1), 3] = 0.0
        return o

    def _triangulate(self, Ja, Ua, Jb, Ub, HBA):
        pa, pb = self.proj[self.a].P, self.P_BA
        out = Ja.copy()
        jb = self._carry(Jb, HBA)
        for j in range(len(Ja)):
            ok2 = Ua is not None and Ua[j, 2] >= CONF and Ua[j, 0] >= 0 and Ub[j, 2] >= CONF and Ub[j, 0] >= 0
            if ok2:
                ua, ub = Ua[j, :2], Ub[j, :2]
                A = np.array([ua[0] * pa[2] - pa[0], ua[1] * pa[2] - pa[1], ub[0] * pb[2] - pb[0], ub[1] * pb[2] - pb[1]])
                X = np.linalg.svd(A)[2][-1]
                if abs(X[3]) > 1e-9:
                    X = X[:3] / X[3]
                    ea = np.hypot(*(project(pa, X[None])[0] - ua)); eb = np.hypot(*(project(pb, X[None])[0] - ub))
                    near_a = not (Ja[j, 3] >= CONF and Ja[j, 2] > 0.3) or np.linalg.norm(X - Ja[j, :3]) < 0.5
                    if X[2] > 0.3 and ea < MAX_REPROJ and eb < MAX_REPROJ and near_a:
                        out[j, :3] = X; out[j, 3] = max(Ua[j, 2], Ub[j, 2]); self.stats['tri'] += 1
                        continue
            # one view only (or a bad triangulation): the more confident depth estimate
            self.stats['fallback'] += 1
            if jb[j, 3] > out[j, 3] or not (Ja[j, 3] > 0 and Ja[j, 2] > 0.1):
                if jb[j, 3] > 0:
                    out[j] = jb[j]
        return out
