import sys
import types
import unittest
from importlib.metadata import EntryPoint

import numpy as np
import tensorflow as tf
import torch
import gymnasium as gym
from gymnasium import spaces
import jlab_opt_control.envs as envs
from jlab_opt_control.envs.circle_env import Circle2D
from jlab_opt_control.envs import plugin_loading
from jlab_opt_control.utils.cfg_utils import cfg_get


class TestCfgUtils(unittest.TestCase):

    def test_get_existing_key(self):
        data = {'learning_rate': '0.001', 'batch_size': 64}
        self.assertEqual(cfg_get(data, 'batch_size', 0), 64)

    def test_get_string_value(self):
        data = {'name': 'KerasTD3'}
        self.assertEqual(cfg_get(data, 'name', ''), 'KerasTD3')

    def test_get_missing_key_returns_default(self):
        data = {'a': 1}
        self.assertEqual(cfg_get(data, 'missing', 42), 42)

    def test_get_missing_key_default_none(self):
        data = {}
        self.assertIsNone(cfg_get(data, 'missing'))

    def test_get_falsy_value_not_replaced_by_default(self):
        data = {'flag': 0}
        self.assertEqual(cfg_get(data, 'flag', 99), 0)

    def test_get_nested_dict_value(self):
        data = {'layers': [256, 256]}
        result = cfg_get(data, 'layers', [])
        self.assertEqual(result, [256, 256])


class TestCircle2DEnv(unittest.TestCase):

    def _make_env(self, rdm_reset_mode='fixed', statefull=True, max_episode_steps=1):
        return Circle2D(rdm_reset_mode=rdm_reset_mode, statefull=statefull, max_episode_steps=max_episode_steps)

    # --- spaces ---

    def test_action_space_shape(self):
        env = self._make_env()
        self.assertEqual(env.action_space.shape, (2,))

    def test_observation_space_shape(self):
        env = self._make_env()
        self.assertEqual(env.observation_space.shape, (2,))

    def test_action_bounds(self):
        env = self._make_env()
        np.testing.assert_array_equal(env.action_space.low,  [-1., -1.])
        np.testing.assert_array_equal(env.action_space.high, [ 1.,  1.])

    # --- reset ---

    def test_reset_returns_obs_and_info(self):
        env = self._make_env()
        result = env.reset()
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_reset_fixed_mode_returns_zeros(self):
        env = self._make_env(rdm_reset_mode='fixed')
        state, _ = env.reset()
        np.testing.assert_array_equal(state, np.zeros(2))

    def test_reset_uniform_mode_returns_array(self):
        env = self._make_env(rdm_reset_mode='uniform')
        state, _ = env.reset()
        self.assertEqual(state.shape, (2,))

    # --- step ---

    def test_step_returns_five_tuple(self):
        env = self._make_env()
        env.reset()
        result = env.step(env.action_space.sample())
        self.assertEqual(len(result), 5)

    def test_step_reward_is_positive(self):
        # Reward is always exp-based, so always > 0
        env = self._make_env()
        env.reset()
        _, reward, _, _, _ = env.step(np.array([0.67, 0.67]))
        self.assertGreater(reward, 0.0)

    def test_step_reward_at_target_is_high(self):
        # Moving close to radius=0.95 from origin should yield a high reward
        env = self._make_env(statefull=False)
        env.reset()
        # Action that places agent near circle of radius 0.95
        action = np.array([0.95 / np.sqrt(2), 0.95 / np.sqrt(2)])
        _, reward, _, _, _ = env.step(action)
        self.assertGreater(reward, 1.0)

    def test_max_episode_steps_triggers_done(self):
        env = self._make_env(max_episode_steps=3)
        env.reset()
        done = False
        steps = 0
        while not done:
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            done = term or trunc
            steps += 1
            if steps > 10:
                break
        self.assertLessEqual(steps, 3)

    def test_statefull_accumulates(self):
        env = self._make_env(statefull=True)
        env.reset()
        action = np.array([0.5, 0.0])
        state1, _, _, _, _ = env.step(action)
        state2, _, _, _, _ = env.step(action)
        # Each step adds the action to state
        self.assertAlmostEqual(float(state2[0]), float(state1[0]) + 0.5, places=5)

    def test_stateless_ignores_history(self):
        env = self._make_env(statefull=False)
        env.reset()
        action = np.array([0.3, 0.4])
        state1, _, _, _, _ = env.step(action)
        state2, _, _, _, _ = env.step(action)
        # Stateless: state == last action, both steps same action → same state
        np.testing.assert_array_almost_equal(state1, state2)

    def test_nsteps_resets_after_env_reset(self):
        env = self._make_env(max_episode_steps=2)
        env.reset()
        env.step(env.action_space.sample())
        env.step(env.action_space.sample())
        env.reset()
        # After reset, a new episode should run to 2 steps again
        _, _, term1, trunc1, _ = env.step(env.action_space.sample())
        self.assertFalse(term1 or trunc1)
        _, _, term2, trunc2, _ = env.step(env.action_space.sample())
        self.assertTrue(term2 or trunc2)

    def test_default_backend_is_numpy(self):
        env = self._make_env()
        self.assertEqual(env.backend, 'numpy')

    def test_batch_size_is_rejected_for_numpy_backend(self):
        env = self._make_env()
        with self.assertRaises(NotImplementedError):
            env.reset(batch_size=4)

    # --- registry ---

    def test_registry_statefull(self):
        env = envs.make('DnC2s-Circle2D-Statefull-v0')
        self.assertIsInstance(env, Circle2D)
        self.assertTrue(env.statefull)

    def test_registry_stateless(self):
        env = envs.make('DnC2s-Circle2D-Stateless-v0')
        self.assertIsInstance(env, Circle2D)
        self.assertFalse(env.statefull)

    def test_registry_invalid_id_raises(self):
        with self.assertRaises(Exception):
            envs.make('NotAnEnv-v0')

    def test_list_registered_envs(self):
        registered = envs.list_registered_modules()
        self.assertIn('DnC2s-Circle2D-Statefull-v0', registered)
        self.assertIn('DnC2s-Circle2D-Stateless-v0', registered)

    # --- action space sampling stays in bounds ---

    def test_sampled_action_in_bounds(self):
        env = self._make_env()
        for _ in range(20):
            action = env.action_space.sample()
            self.assertTrue(np.all(action >= -1.0))
            self.assertTrue(np.all(action <=  1.0))


class TestCircle2DEnvTensorFlowBackend(unittest.TestCase):
    """backend='tensorflow' -- differentiable, dual calling convention."""

    def _make_env(self, max_episode_steps=1):
        return Circle2D(backend='tensorflow', rdm_reset_mode='uniform',
                         statefull=True, max_episode_steps=max_episode_steps)

    def test_single_mode_step_returns_plain_types(self):
        env = self._make_env()
        env.reset()
        state, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        self.assertIsInstance(state, np.ndarray)
        self.assertEqual(state.shape, (2,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)

    def test_batched_mode_shapes(self):
        env = self._make_env()
        states, _ = env.reset(batch_size=8)
        self.assertEqual(states.shape, (8, 2))
        actions = tf.zeros([8, 2])
        next_states, reward, terminated, truncated, _ = env.step(actions)
        self.assertEqual(next_states.shape, (8, 2))
        self.assertEqual(reward.shape, (8,))
        self.assertEqual(terminated.shape, (8,))
        self.assertEqual(truncated.shape, (8,))

    def test_gradient_flows_through_step(self):
        env = self._make_env()
        env.reset(batch_size=4)
        actions = tf.Variable(tf.zeros([4, 2]))
        with tf.GradientTape() as tape:
            _, reward, _, _, _ = env.step(actions)
            loss = -tf.reduce_mean(reward)
        gradient = tape.gradient(loss, actions)
        self.assertIsNotNone(gradient)
        self.assertGreater(float(tf.reduce_sum(tf.abs(gradient))), 0.0)

    def test_registry_instantiation(self):
        env = envs.make('DnC2s-Circle2D-Diff-TF-v0')
        self.assertEqual(env.backend, 'tensorflow')


class TestCircle2DEnvTorchBackend(unittest.TestCase):
    """backend='torch' -- differentiable, dual calling convention."""

    def _make_env(self, max_episode_steps=1):
        return Circle2D(backend='torch', rdm_reset_mode='uniform',
                         statefull=True, max_episode_steps=max_episode_steps)

    def test_single_mode_step_returns_plain_types(self):
        env = self._make_env()
        env.reset()
        state, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        self.assertIsInstance(state, np.ndarray)
        self.assertEqual(state.shape, (2,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)

    def test_batched_mode_shapes(self):
        env = self._make_env()
        states, _ = env.reset(batch_size=8)
        self.assertEqual(tuple(states.shape), (8, 2))
        actions = torch.zeros(8, 2)
        next_states, reward, terminated, truncated, _ = env.step(actions)
        self.assertEqual(tuple(next_states.shape), (8, 2))
        self.assertEqual(tuple(reward.shape), (8,))
        self.assertEqual(tuple(terminated.shape), (8,))
        self.assertEqual(tuple(truncated.shape), (8,))

    def test_gradient_flows_through_step(self):
        env = self._make_env()
        env.reset(batch_size=4)
        actions = torch.zeros(4, 2, requires_grad=True)
        _, reward, _, _, _ = env.step(actions)
        loss = -reward.mean()
        loss.backward()
        self.assertIsNotNone(actions.grad)
        self.assertGreater(float(actions.grad.abs().sum()), 0.0)

    def test_registry_instantiation(self):
        env = envs.make('DnC2s-Circle2D-Diff-Torch-v0')
        self.assertEqual(env.backend, 'torch')


class FixturePluginEnv(gym.Env):
    """Minimal env standing in for an installed third-party env package."""

    action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
    observation_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(1, dtype=np.float32), 0.0, True, False, {}


def _register_fixture_env():
    gym.register(id='FixtureEnv-v0', entry_point=FixturePluginEnv)


def _register_namespaced_env():
    gym.register(id='NS-Fixture-v0', entry_point=FixturePluginEnv)


class TestEnvPluginLoading(unittest.TestCase):
    """Installed packages declaring 'gymnasium.envs' entry points self-register
    (the plugin system Gymnasium removed in v1.0.0, restored by plugin_loading)."""

    PLUGIN_MODULE = 'fake_gymnasium_env_plugin'

    def setUp(self):
        module = types.ModuleType(self.PLUGIN_MODULE)
        module.register_fixture = _register_fixture_env
        module.register_namespaced = _register_namespaced_env
        self._saved_module = sys.modules.get(self.PLUGIN_MODULE)
        sys.modules[self.PLUGIN_MODULE] = module
        self._saved_eps = plugin_loading.entry_points
        # 'broken' first: a failed plugin must not leak its id namespace into
        # the plugins loaded after it.
        plugin_loading.entry_points = lambda group: [
            EntryPoint('broken', 'package_that_does_not_exist_xyz:register_envs',
                       'gymnasium.envs'),
            EntryPoint('__root__', f'{self.PLUGIN_MODULE}:register_fixture',
                       'gymnasium.envs'),
            EntryPoint('fixns', f'{self.PLUGIN_MODULE}:register_namespaced',
                       'gymnasium.envs'),
        ]

    def tearDown(self):
        plugin_loading.entry_points = self._saved_eps
        if self._saved_module is None:
            sys.modules.pop(self.PLUGIN_MODULE, None)
        else:
            sys.modules[self.PLUGIN_MODULE] = self._saved_module
        for env_id in ('FixtureEnv-v0', 'fixns/NS-Fixture-v0'):
            gym.envs.registry.pop(env_id, None)

    def test_plugins_register_into_gymnasium_registry(self):
        loaded = plugin_loading.load_plugin_envs()
        # The broken plugin is logged and skipped, not raised.
        self.assertEqual(loaded, ['__root__', 'fixns'])
        self.assertIn('FixtureEnv-v0', gym.envs.registry)
        # Non-'__root__' plugin names namespace the ids they register.
        self.assertIn('fixns/NS-Fixture-v0', gym.envs.registry)

    def test_gym_make_resolves_discovered_env(self):
        plugin_loading.load_plugin_envs()
        env = gym.make('FixtureEnv-v0')
        self.assertIsInstance(env.unwrapped, FixturePluginEnv)
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs.shape, (1,))
        obs, reward, terminated, truncated, _ = env.step(np.zeros(1, dtype=np.float32))
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_lazy_module_colon_id_resolves(self):
        # The 'module:EnvId-vN' form gym.make accepts (and the driver's gym
        # branch now forwards): imports the module, then looks the id up.
        plugin_loading.load_plugin_envs()
        env = gym.make(f'{self.PLUGIN_MODULE}:FixtureEnv-v0')
        self.assertIsInstance(env.unwrapped, FixturePluginEnv)


if __name__ == '__main__':
    unittest.main()
