import numpy as np

from humanoid_wbc.simulation.batting import Batting, PLATE
from humanoid_wbc.tasks.batting import evaluate


def test_tee_requires_barrel_contact_and_recovers():
    scene = Batting()
    for _ in range(500):
        scene.step()
    np.testing.assert_allclose(scene.ball.qpos[:3], PLATE, atol=.0001)
    assert scene.hit is None
    result = evaluate(scene, 2.8)
    assert result['passed'], result
    assert scene.phases == ['READY', 'WINDUP', 'SWING', 'CONTACT', 'FOLLOW_THROUGH', 'RECOVER', 'READY']
    assert scene.hit['velocity_m_s'][0] > .3
    assert scene.exit[0] > .3
    assert scene.ball.qpos[0] > PLATE[0]+.1
    scene.reset()
    assert scene.hit is None and scene.exit is None
