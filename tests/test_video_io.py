from tennis_fh.video_io import iter_frames, probe_video


def test_probe(synthetic_video):
    info = probe_video(synthetic_video)
    assert (info["width"], info["height"]) == (320, 240)
    assert abs(info["fps"] - 10) < 1e-6
    assert info["frame_count"] == 30


def test_iter_frames_stride_and_timestamps(synthetic_video):
    out = [(i, t) for i, t, _ in iter_frames(synthetic_video, 10.0, stride=3)]
    assert [i for i, _ in out] == list(range(0, 30, 3))
    assert all(abs(t - i / 10.0) < 1e-9 for i, t in out)


def test_iter_frames_window(synthetic_video):
    out = [i for i, _, _ in iter_frames(synthetic_video, 10.0, start_s=1.0, end_s=2.0)]
    assert out == list(range(10, 20))
