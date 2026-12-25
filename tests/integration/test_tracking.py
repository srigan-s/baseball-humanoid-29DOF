import json

import mujoco
import numpy as np

from humanoid_wbc.simulation.baseball import BaseballScene, Physics, PLATE_X
from humanoid_wbc.simulation.baseball_viewer import PitchPreview
from humanoid_wbc.tasks.tracking import benchmark, pitch


def test_stereo_preview_uses_noisy_frames_and_coasts_through_gaps():
    scene = BaseballScene(Physics.load())
    truth, hit = pitch(scene, 42)
    preview = PitchPreview(42, scene.cfg.gravity_m_s2)
    for frame, row in enumerate(truth[:11]):
        preview.sample(row[0], row[1:4])
        if frame == 0:
            assert not np.array_equal(preview.tracker.state[:3], row[1:4])
        if frame == 7:
            accepted = preview.tracker.accepted
        if frame == 9:
            assert preview.tracker.accepted == accepted
            assert preview.tracker.time == row[0]
    assert preview.tracker.rejected == 1
    prediction = preview.tracker.intercept(PLATE_X)
    assert np.linalg.norm(prediction.position-hit[1:]) < .06
    graphics = mujoco.MjvScene(scene.model, maxgeom=32)
    assert 'Plate in' in preview.draw(graphics, truth[10, 0])
    ellipse = graphics.geoms[graphics.ngeom-1]
    np.testing.assert_allclose(ellipse.pos, prediction.position, atol=1e-6)
    axes = ellipse.mat.reshape(3, 3)[1:, 1:]
    np.testing.assert_allclose(axes@np.diag((ellipse.size[1:]/2)**2)@axes.T,
                               prediction.covariance[1:, 1:], atol=1e-9)


def test_paired_tracking_benchmark_keeps_all_methods_and_dropouts(tmp_path):
    result = benchmark(tmp_path, 2, 42)
    rows = json.loads((tmp_path/'trials.json').read_text())['trials']
    assert len(rows) == 16
    for regime in ('nominal', 'degraded'):
        group = {r['method']: r for r in result['summary'] if r['regime'] == regime}
        assert set(group) == {'raw', 'cv', 'ballistic_kf', 'stereo_ekf'}
        assert len({r['drops'] for r in group.values()}) == 1
        assert group['ballistic_kf']['plate_rmse_m'] < group['cv']['plate_rmse_m']
        assert group['ballistic_kf']['velocity_rmse_m_s'] < group['raw']['velocity_rmse_m_s']
        assert group['stereo_ekf']['forecasts'] == 2
        if regime == 'degraded':
            assert group['ballistic_kf']['rejected'] >= 2
            assert group['ballistic_kf']['drops'] >= 4
