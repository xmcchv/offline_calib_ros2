"""帧同步配对的单元测试（合成时间戳，不依赖 rosbag）。"""
import numpy as np

import bag_extract as BE

S = 1_000_000_000


def _ns(sec):
    return int(round(sec * S))


def test_pair_frames_basic_and_clock_offset():
    """规则采样：全部保留，配对索引正确，时钟偏移等于固定延迟。"""
    pc = np.arange(20, dtype=np.int64) * _ns(0.1)
    img = pc + _ns(0.03)
    r = BE.pair_frames(pc, img)
    assert r["keep"].all()
    assert np.all(np.abs(r["dt_ns"]) == _ns(0.03))
    assert np.array_equal(r["img_idx"], np.arange(20))
    assert abs(r["offset_ns"]) == _ns(0.03)
    assert r["n_hard_drop"] == 0 and r["n_robust_drop"] == 0
    assert r["dynamic_tol_ns"] == BE.PAIR_TOL_NS


def test_pair_frames_hard_drop_on_missing_images():
    """连续丢帧导致部分点云帧超出固定容差，应被硬剔除。"""
    pc = np.arange(20, dtype=np.int64) * _ns(0.1)
    img = pc + _ns(0.03)
    img = np.delete(img, [7, 8, 9])
    r = BE.pair_frames(pc, img)
    assert r["n_hard_drop"] >= 1
    assert not r["keep"][8]
    assert r["keep"].sum() + r["n_hard_drop"] == len(pc)


def test_pair_frames_robust_drop_with_small_k():
    """小的 MAD 倍数应触发动态剔除；默认倍数保持保守。"""
    pc = np.arange(30, dtype=np.int64) * _ns(0.1)
    jitter = [0.020 + 0.001 * (i % 5) for i in range(30)]
    img = pc + np.array([_ns(v) for v in jitter], dtype=np.int64)

    default = BE.pair_frames(pc, img)
    strict = BE.pair_frames(pc, img, robust_k=0.0)
    assert default["n_robust_drop"] == 0
    assert strict["n_robust_drop"] > 0
    assert strict["dynamic_tol_ns"] < default["dynamic_tol_ns"]
    assert strict["keep"].sum() < default["keep"].sum()


def test_pair_frames_robust_can_be_disabled():
    """robust_k=None 退化为原来的固定阈值行为。"""
    pc = np.arange(20, dtype=np.int64) * _ns(0.1)
    img = pc + np.array([_ns(0.020 + 0.001 * (i % 4)) for i in range(20)])
    off = BE.pair_frames(pc, img, robust_k=None)
    assert off["dynamic_tol_ns"] == BE.PAIR_TOL_NS
    assert off["n_robust_drop"] == 0
    assert off["keep"].all()


def test_pair_frames_empty_inputs():
    for pc, img in ((np.zeros(0, np.int64), np.zeros(0, np.int64)),
                    (np.array([1, 2]), np.zeros(0, np.int64)),
                    (np.zeros(0, np.int64), np.array([1, 2]))):
        r = BE.pair_frames(pc, img)
        assert len(r["img_idx"]) == 0
        assert len(r["keep"]) == 0
        assert r["n_hard_drop"] == 0 and r["n_robust_drop"] == 0


def test_pair_frames_does_not_mutate_inputs():
    pc = np.arange(10, dtype=np.int64) * _ns(0.1)
    img = pc + _ns(0.03)
    pc0, img0 = pc.copy(), img.copy()
    BE.pair_frames(pc, img)
    assert np.array_equal(pc, pc0) and np.array_equal(img, img0)
