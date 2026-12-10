# Copyright 2026 The Orbax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Base test for Checkpointer."""

# pylint: disable=missing-class-docstring,protected-access,missing-function-docstring

import asyncio
import datetime
import threading
from typing import Any, Sequence
from unittest import mock

from absl.testing import parameterized
from etils import epath
from orbax.checkpoint import test_utils
from orbax.checkpoint._src.path import atomicity
from orbax.checkpoint._src.serialization import serialization
import orbax.checkpoint.experimental.v1 as ocp
from orbax.checkpoint.experimental.v1._src.layout import checkpoint_layout
from orbax.checkpoint.experimental.v1._src.path import step as path_step_lib
from orbax.checkpoint.experimental.v1._src.synchronization import multihost
from orbax.checkpoint.experimental.v1._src.testing import array_utils as array_test_utils
from orbax.checkpoint.experimental.v1._src.testing import handler_utils
from orbax.checkpoint.experimental.v1._src.testing import tree_utils as tree_test_utils
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types

STATE_CHECKPOINTABLE_KEY = checkpoint_layout.STATE_CHECKPOINTABLE_KEY
Checkpointer = ocp.training.Checkpointer
save_decision_policies = ocp.training.save_decision_policies
preservation_policies = ocp.training.preservation_policies

RootMetadata = ocp.training.RootMetadata
CheckpointMetadata = ocp.training.CheckpointMetadata

Foo = handler_utils.Foo
Bar = handler_utils.Bar
Baz = handler_utils.Baz
AbstractFoo = handler_utils.AbstractFoo
AbstractBar = handler_utils.AbstractBar
AbstractBaz = handler_utils.AbstractBaz

ocp.handlers.register_handler(handler_utils.BazHandler)


class CheckpointerTestBase:

  class Test(parameterized.TestCase):
    """Test class."""

    def setUp(self):
      super().setUp()

      pytree, abstract_pytree = array_test_utils.create_sharded_pytree()
      numpy_pytree, abstract_numpy_pytree = (
          array_test_utils.create_numpy_pytree()
      )
      self.pytree = {
          'jax_array': pytree,
          'numpy_array': numpy_pytree,
      }
      self.abstract_pytree = {
          'jax_array': abstract_pytree,
          'numpy_array': abstract_numpy_pytree,
      }

      self.directory = epath.Path(
          self.create_tempdir(name='checkpointing_test').full_path
      )

      test_utils.set_tensorstore_driver_for_test()
      test_utils.sync_global_processes('CheckpointerTest:setup_complete')

    def tearDown(self):
      test_utils.sync_global_processes('CheckpointerTest:tests_complete')
      super().tearDown()

    def save(
        self,
        checkpointer: Checkpointer,
        step: int,
        state: tree_types.PyTreeOf[tree_types.Leaf],
        metrics: tree_types.JsonType | None = None,
        custom_metadata: tree_types.JsonType | None = None,
    ) -> bool:
      """Saves pytree with v1 Checkpointer."""
      return checkpointer.save(
          step,
          state,
          metrics=metrics,
          custom_metadata=custom_metadata,
      )

    def save_checkpointables(
        self,
        checkpointer: Checkpointer,
        step: int,
        checkpointables: dict[str, Any],
        metrics: tree_types.JsonType | None = None,
        custom_metadata: tree_types.JsonType | None = None,
    ) -> bool:
      """Saves checkpointables with v1 Checkpointer."""
      return checkpointer.save_checkpointables(
          step,
          checkpointables,
          metrics=metrics,
          custom_metadata=custom_metadata,
      )

    def test_properties(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.assertEqual(checkpointer.directory, self.directory)
      self.assertEmpty(checkpointer.checkpoints)
      self.assertIsNone(checkpointer.latest)

    def test_save_restore_pytree(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save(checkpointer, 0, self.pytree)

      with self.subTest('with_abstract_pytree'):
        loaded = checkpointer.load(0, self.abstract_pytree)
        test_utils.assert_tree_equal(self, self.pytree, loaded)

      with self.subTest('without_abstract_pytree'):
        if multihost.is_pathways_backend():
          self.skipTest('Must provide abstract_pytree for Pathways.')
        loaded = checkpointer.load(0)
        test_utils.assert_tree_equal(self, self.pytree, loaded)

    def test_save_load_with_specific_name(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      checkpointer.save(0, self.pytree, checkpointable_name='state')
      loaded = checkpointer.load(
          0, abstract_state=self.abstract_pytree, checkpointable_name='state'
      )
      test_utils.assert_tree_equal(self, self.pytree, loaded)

    def test_save_checkpointables_load(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      checkpointer.save_checkpointables(0, {'state': self.pytree})
      loaded = checkpointer.load(
          0, abstract_state=self.abstract_pytree, checkpointable_name='state'
      )
      test_utils.assert_tree_equal(self, self.pytree, loaded)

    @parameterized.parameters((True,), (False,))
    def test_load_latest(self, latest_arg_is_none):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save(checkpointer, 0, self.pytree, metrics={'loss': 0.5})
      new_pytree = {
          'jax_array': self.pytree['jax_array'],
          'numpy_array': array_test_utils.create_numpy_pytree(add=1)[0],
      }
      self.save(checkpointer, 1, new_pytree, metrics={'loss': 0.4})

      latest = checkpointer.latest
      self.assertIsInstance(latest, ocp.training.CheckpointMetadata)
      self.assertEqual(latest.step, 1)
      self.assertDictEqual(latest.metrics, {'loss': 0.4})

      if latest_arg_is_none:
        loaded = checkpointer.load(abstract_state=self.abstract_pytree)
      else:
        loaded = checkpointer.load(latest, self.abstract_pytree)

      test_utils.assert_tree_equal(self, new_pytree, loaded)

    def test_overwrites(self):
      plus_one_pytree, _ = array_test_utils.create_numpy_pytree(add=1)
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save(checkpointer, 0, self.pytree)
      checkpointer.save(0, plus_one_pytree, overwrite=True)
      test_utils.assert_tree_equal(self, plus_one_pytree, checkpointer.load(0))

    def test_step_already_exists(self):
      plus_one_pytree, _ = array_test_utils.create_numpy_pytree(add=1)
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save(checkpointer, 0, self.pytree)
      with self.assertRaises(ocp.training.errors.StepAlreadyExistsError):
        checkpointer.save(0, plus_one_pytree)

    def test_load_non_existent_step(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save(checkpointer, 0, self.pytree)
      with self.subTest('load'):
        with self.assertRaises(FileNotFoundError):
          checkpointer.load(1)
      with self.subTest('metadata'):
        with self.assertRaises(FileNotFoundError):
          checkpointer.metadata(1)

    @parameterized.parameters(
        (save_decision_policies.ContinuousCheckpointingPolicy(), range(10)),
        (save_decision_policies.FixedIntervalPolicy(1), range(10)),
        (save_decision_policies.FixedIntervalPolicy(2), range(0, 10, 2)),
        (
            save_decision_policies.AnySavePolicy([
                save_decision_policies.SpecificStepsPolicy((2, 3, 6)),
                save_decision_policies.InitialSavePolicy(),
            ]),
            [0, 2, 3, 6],
        ),
    )
    def test_steps(
        self,
        policy: save_decision_policies.SaveDecisionPolicy,
        expected_steps: Sequence[int],
    ):
      num_steps = 10
      checkpointer = Checkpointer(self.directory, save_decision_policy=policy)
      self.enter_context(checkpointer)
      for step in range(num_steps):
        self.assertEqual(checkpointer.should_save(step), step in expected_steps)
        saved = self.save(checkpointer, step, self.pytree)
        self.assertEqual(saved, step in expected_steps)

      self.assertLen(checkpointer.checkpoints, len(expected_steps))
      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], expected_steps
      )
      assert checkpointer.latest is not None
      self.assertEqual(checkpointer.latest.step, expected_steps[-1])

    def test_force_save_ignores_save_decision_policy(self):
      checkpointer = Checkpointer(
          self.directory,
          save_decision_policy=save_decision_policies.FixedIntervalPolicy(2),
      )
      self.enter_context(checkpointer)

      self.assertTrue(checkpointer.save(0, self.pytree))
      self.assertFalse(checkpointer.save(1, self.pytree))
      self.assertTrue(checkpointer.save(2, self.pytree))

      self.assertLen(checkpointer.checkpoints, 2)
      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], [0, 2]
      )

      self.assertTrue(checkpointer.save(3, self.pytree, force=True))
      self.assertTrue(checkpointer.save(4, self.pytree, force=True))
      self.assertTrue(checkpointer.save(5, self.pytree, force=True))

      self.assertLen(checkpointer.checkpoints, 5)
      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], [0, 2, 3, 4, 5]
      )

    def test_garbage_collection(self):
      self.skipTest('TODO(cpgaffney): Implement.')

    def test_reload(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save(checkpointer, 0, self.pytree)
      self.save(checkpointer, 1, self.pytree)
      self.assertLen(checkpointer.checkpoints, 2)
      assert checkpointer.latest is not None
      self.assertEqual(checkpointer.latest.step, 1)

      (self.directory / '1').rmtree(missing_ok=True)

      # Properties still reflect cached state before reload.
      self.assertLen(checkpointer.checkpoints, 2)
      assert checkpointer.latest is not None
      self.assertEqual(checkpointer.latest.step, 1)

      checkpointer.reload()

      self.assertLen(checkpointer.checkpoints, 1)
      assert checkpointer.latest is not None
      self.assertEqual(checkpointer.latest.step, 0)

    def test_default_save_decision_policy(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.assertIsInstance(
          checkpointer._save_decision_policy,
          save_decision_policies.ContinuousCheckpointingPolicy,
      )
      self.assertIsNone(
          checkpointer._save_decision_policy.target_interval_steps
      )

    def test_skips_when_ongoing_save(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      saved_0 = checkpointer.save_async(0, self.pytree)
      self.assertIsNotNone(saved_0)
      saved_1 = checkpointer.save(1, self.pytree)
      self.assertTrue(saved_0.result())
      self.assertFalse(saved_1)
      self.assertLen(checkpointer.checkpoints, 1)
      assert checkpointer.latest is not None
      self.assertEqual(checkpointer.latest.step, 0)

    def test_constrained_continuous_checkpointing_dynamic_deferral(self):
      policy = save_decision_policies.ContinuousCheckpointingPolicy(
          target_interval_steps=4,
          deferral_save_time_percentile=0.9,
      )
      checkpointer = Checkpointer(
          self.directory, save_decision_policy=policy
      )
      self.enter_context(checkpointer)

      def simulate_history():
        # Enough history to pass the warmup guard: 3 saves of 20s each and a
        # full window of 10s steps.
        policy._save_durations_secs.clear()
        policy._save_durations_secs.extend([20.0] * 3)
        policy._step_durations_secs.clear()
        policy._step_durations_secs.extend([10.0] * 20)
        policy._last_observed_step_time = None

      self.assertTrue(checkpointer.save(0, self.pytree))  # pyrefly: ignore[bad-argument-type]
      simulate_history()
      self.assertTrue(checkpointer.save(1, self.pytree))  # pyrefly: ignore[bad-argument-type]
      simulate_history()
      self.assertFalse(checkpointer.save(2, self.pytree))  # pyrefly: ignore[bad-argument-type]
      simulate_history()
      self.assertFalse(checkpointer.save(3, self.pytree))  # pyrefly: ignore[bad-argument-type]
      self.assertTrue(checkpointer.save(4, self.pytree))  # pyrefly: ignore[bad-argument-type]
      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], [0, 1, 4]
      )

    def test_constrained_continuous_checkpointing_cancels_ongoing_continuous_save(
        self,
    ):
      policy = save_decision_policies.ContinuousCheckpointingPolicy(
          target_interval_steps=4,
      )
      checkpointer = Checkpointer(self.directory, save_decision_policy=policy)
      self.enter_context(checkpointer)

      self.assertTrue(checkpointer.save(0, self.pytree))

      step_3_commit_started = threading.Event()
      original_on_commit_callback = atomicity.on_commit_callback

      async def mock_on_commit_callback(tmpdir, *args, **kwargs):
        if tmpdir.get_final().name == '3':
          step_3_commit_started.set()
          await asyncio.sleep(10)
        return await original_on_commit_callback(tmpdir, *args, **kwargs)

      with mock.patch.object(
          atomicity, 'on_commit_callback', new=mock_on_commit_callback
      ):
        response_3 = checkpointer.save_async(3, self.pytree)
        self.assertIsNotNone(response_3)
        if multihost.is_primary_host(0):
          self.assertTrue(step_3_commit_started.wait(timeout=5.0))
        test_utils.sync_global_processes('v1_step_3_in_flight')

        # Querying should_save(4) is side-effect-free and must not cancel the
        # ongoing opportunistic save at step 3.
        self.assertTrue(checkpointer.should_save(4))
        self.assertTrue(checkpointer._manager.is_saving_in_progress())

        # Saving target step 4 cancels the ongoing save at step 3 and saves 4.
        self.assertTrue(checkpointer.save(4, self.pytree))
        self.assertSequenceEqual(
            [c.step for c in checkpointer.checkpoints], [0, 4]
        )
        self.assertFalse((self.directory / '3').exists())
        self.assertTrue((self.directory / '4').exists())

    def test_constrained_continuous_checkpointing_ignores_ongoing_save(self):
      policy = save_decision_policies.ContinuousCheckpointingPolicy(
          target_interval_steps=2
      )
      checkpointer = Checkpointer(self.directory, save_decision_policy=policy)
      self.enter_context(checkpointer)
      self.assertTrue(checkpointer.save(0, self.pytree))

      # Simulate an ongoing save for all subsequent save decisions.
      with mock.patch.object(
          checkpointer._manager, 'is_saving_in_progress', return_value=True
      ):
        for step in range(1, 5):
          expected = step % 2 == 0
          self.assertEqual(checkpointer.should_save(step), expected)
          self.assertEqual(checkpointer.save(step, self.pytree), expected)

      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], [0, 2, 4]
      )

    def test_constrained_continuous_checkpointing_ignores_minimum_interval(
        self,
    ):
      policy = save_decision_policies.ContinuousCheckpointingPolicy(
          minimum_interval_secs=3600,
          target_interval_steps=4,
      )
      checkpointer = Checkpointer(
          self.directory,
          save_decision_policy=policy,
          preservation_policy=preservation_policies.PreserveAll(),
      )
      self.enter_context(checkpointer)
      expected_steps = [0, 4, 8]
      for step in range(10):
        self.assertEqual(checkpointer.should_save(step), step in expected_steps)
        self.assertEqual(
            checkpointer.save(step, self.pytree), step in expected_steps
        )

      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], expected_steps
      )

    @parameterized.named_parameters(
        dict(
            testcase_name='continuous',
            policy=save_decision_policies.ContinuousCheckpointingPolicy(
                target_interval_steps=3
            ),
        ),
        dict(
            testcase_name='nested_in_any_save_policy',
            policy=save_decision_policies.AnySavePolicy([
                save_decision_policies.InitialSavePolicy(),
                save_decision_policies.ContinuousCheckpointingPolicy(
                    target_interval_steps=3
                ),
                save_decision_policies.PreemptionCheckpointingPolicy(),
            ]),
        ),
    )
    def test_constrained_continuous_checkpointing_default_preservation(
        self, policy
    ):
      checkpointer = Checkpointer(self.directory, save_decision_policy=policy)
      self.enter_context(checkpointer)
      for step in range(10):
        # Saves are synchronous, so every step is saved.
        self.assertTrue(checkpointer.save(step, self.pytree))

      # All steps at `target_interval_steps`, plus the latest 2 steps.
      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], [0, 3, 6, 8, 9]
      )

    @parameterized.named_parameters(
        dict(
            testcase_name='no_target_interval',
            save_decision_policy=(
                save_decision_policies.ContinuousCheckpointingPolicy()
            ),
            preservation_policy=None,
        ),
        dict(
            testcase_name='explicit_preservation_policy',
            save_decision_policy=(
                save_decision_policies.ContinuousCheckpointingPolicy(
                    target_interval_steps=3
                )
            ),
            preservation_policy=preservation_policies.PreserveAll(),
        ),
    )
    def test_continuous_checkpointing_preserves_all(
        self, save_decision_policy, preservation_policy
    ):
      checkpointer = Checkpointer(
          self.directory,
          save_decision_policy=save_decision_policy,
          preservation_policy=preservation_policy,
      )
      self.enter_context(checkpointer)
      for step in range(10):
        self.assertTrue(checkpointer.save(step, self.pytree))

      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], range(10)
      )

    def test_multiple_target_intervals_raises(self):
      policy = save_decision_policies.AnySavePolicy([
          save_decision_policies.ContinuousCheckpointingPolicy(
              target_interval_steps=4
          ),
          save_decision_policies.ContinuousCheckpointingPolicy(
              target_interval_steps=5
          ),
      ])
      with self.assertRaisesRegex(ValueError, 'At most one'):
        Checkpointer(self.directory, save_decision_policy=policy)

    def test_save_async(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)

      start_serialize = threading.Event()
      original_serialize = serialization.async_serialize_from_host

      def mock_serialize(*args, **kwargs):
        start_serialize.wait()  # Wait for explicit signal before proceeding.
        return original_serialize(*args, **kwargs)

      # Serialization to disk does not start until receiving an explicit signal.
      self.enter_context(
          mock.patch.object(
              serialization, 'async_serialize_from_host', new=mock_serialize
          )
      )

      step = 0
      response = checkpointer.save_async(step, self.pytree)
      self.assertIsNotNone(response)
      initial_d_files_mtimes = tree_test_utils.get_d_files_mtimes(
          self.directory / str(step)
      )
      self.assertFalse(
          tree_test_utils.is_pytree_checkpoint_complete(
              self.directory / str(step)
          )
      )
      start_serialize.set()

      response.result()
      final_d_files_mtimes = tree_test_utils.get_d_files_mtimes(
          self.directory / str(step)
      )
      self.assertNotEmpty(final_d_files_mtimes)
      self.assertNotEqual(initial_d_files_mtimes, final_d_files_mtimes)
      self.assertTrue(
          tree_test_utils.is_pytree_checkpoint_complete(
              self.directory / str(step)
          )
      )

    def test_save_async_on_complete(self):
      save_policy = save_decision_policies.FixedIntervalPolicy(100)
      checkpointer = Checkpointer(
          self.directory, save_decision_policy=save_policy
      )
      self.enter_context(checkpointer)

      results = []
      condition = threading.Condition()

      def callback(saved):
        with condition:
          results.append(saved)
          condition.notify_all()

      # Step 0 should save
      response = checkpointer.save_async(0, self.pytree)
      self.assertIsNotNone(response)
      response.on_complete(callback)

      with condition:
        while not results:
          if not condition.wait(timeout=10):
            self.fail('Timed out waiting for callback.')

      self.assertEqual(results, [True])
      self.assertTrue(response.result())
      results.clear()

      # Step 1 should not save
      response = checkpointer.save_async(1, self.pytree)
      self.assertIsNone(response)

    def test_save_async_result(self):
      save_policy = save_decision_policies.FixedIntervalPolicy(100)
      checkpointer = Checkpointer(
          self.directory, save_decision_policy=save_policy
      )
      self.enter_context(checkpointer)

      # Step 0 should save
      response = checkpointer.save_async(0, self.pytree)
      self.assertIsNotNone(response)
      self.assertTrue(response.result())

      # Save step 1 (should be skipped by FixedIntervalPolicy(100))
      response2 = checkpointer.save_async(1, self.pytree)
      self.assertIsNone(response2)

    def test_save_async_raises_on_background_failure(self):
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)

      with mock.patch.object(
          checkpointer._manager,
          'wait_until_finished',
          side_effect=RuntimeError('Mocked background save error'),
      ):
        response = checkpointer.save_async(0, self.pytree)
        self.assertIsNotNone(response)
        with self.assertRaisesRegex(
            RuntimeError, 'Mocked background save error'
        ):
          response.result()

    def test_close(self):
      checkpointer = Checkpointer(self.directory)
      step_path = self.directory / '0'
      checkpointer.save_async(0, self.pytree)
      self.assertFalse(step_path.exists())  # Not finalized yet.
      # But a tmp dir should have been created.
      self.assertNotEmpty(list(self.directory.iterdir()))
      checkpointer.close()
      self.assertTrue(step_path.exists())

    def test_context_manager_close(self):
      step_path = self.directory / '0'
      with Checkpointer(self.directory) as checkpointer:
        checkpointer.save_async(0, self.pytree)
        self.assertFalse(step_path.exists())  # Not finalized yet.
        # But a tmp dir should have been created.
        self.assertNotEmpty(list(self.directory.iterdir()))
      self.assertTrue(step_path.exists())

    def test_step_name_format(self):
      checkpointer = Checkpointer(
          self.directory,
          step_name_format=path_step_lib.standard_name_format(
              step_prefix='foo'
          ),
      )
      self.enter_context(checkpointer)
      self.save(checkpointer, 0, self.pytree)
      self.assertTrue((self.directory / 'foo_0').exists())
      self.assertFalse((self.directory / '0').exists())

    @parameterized.product(
        reinitialize_checkpointer=(True, False),
    )
    def test_root_metadata(self, reinitialize_checkpointer):
      checkpointer = Checkpointer(
          self.directory, custom_metadata={'foo': 'bar'}
      )
      self.enter_context(checkpointer)
      if reinitialize_checkpointer:
        # Does not overwrite custom metadata.
        Checkpointer(self.directory, custom_metadata={'baz': 2})
      root_metadata = checkpointer.root_metadata()
      self.assertIsInstance(root_metadata, RootMetadata)
      self.assertDictEqual(root_metadata.custom_metadata, {'foo': 'bar'})

    @parameterized.product(
        reinitialize_checkpointer=(True, False),
    )
    def test_metadata(self, reinitialize_checkpointer):
      checkpointer = Checkpointer(self.directory)
      self.save(
          checkpointer,
          0,
          self.pytree,
          metrics={'loss': 0.5},
          custom_metadata={'baz': 'qux'},
      )
      if reinitialize_checkpointer:
        checkpointer.close()
        checkpointer = Checkpointer(self.directory)
        self.enter_context(checkpointer)
      checkpoint_metadata = checkpointer.metadata(0)
      self.assertIsInstance(checkpoint_metadata, CheckpointMetadata)
      self.assertDictEqual(checkpoint_metadata.custom_metadata, {'baz': 'qux'})
      self.assertDictEqual(checkpoint_metadata.metrics, {'loss': 0.5})
      self.assertIsNotNone(checkpoint_metadata.init_timestamp_nsecs)
      self.assertIsNotNone(checkpoint_metadata.commit_timestamp_nsecs)
      self.assertIsInstance(checkpoint_metadata.metadata, dict)
      self.assertSameElements(
          checkpoint_metadata.metadata.keys(), ['jax_array', 'numpy_array']
      )

    @parameterized.product(
        reinitialize_checkpointer=(True, False),
    )
    def test_checkpointables_metadata(self, reinitialize_checkpointer):
      checkpointer = Checkpointer(self.directory)
      self.save_checkpointables(
          checkpointer,
          0,
          {STATE_CHECKPOINTABLE_KEY: self.pytree, 'baz': Baz(123, 'hi')},
          metrics={'loss': 0.5},
          custom_metadata={'baz': 'qux'},
      )
      if reinitialize_checkpointer:
        checkpointer.close()
        checkpointer = Checkpointer(self.directory)
        self.enter_context(checkpointer)
      checkpoint_metadata = checkpointer.checkpointables_metadata(0)
      self.assertIsInstance(checkpoint_metadata, CheckpointMetadata)
      self.assertDictEqual(checkpoint_metadata.custom_metadata, {'baz': 'qux'})
      self.assertDictEqual(checkpoint_metadata.metrics, {'loss': 0.5})
      self.assertIsNotNone(checkpoint_metadata.init_timestamp_nsecs)
      self.assertIsNotNone(checkpoint_metadata.commit_timestamp_nsecs)
      self.assertIsInstance(checkpoint_metadata.metadata, dict)
      self.assertSameElements(
          checkpoint_metadata.metadata.keys(), [STATE_CHECKPOINTABLE_KEY, 'baz']
      )
      self.assertSameElements(
          checkpoint_metadata.metadata[STATE_CHECKPOINTABLE_KEY].keys(),
          ['jax_array', 'numpy_array'],
      )
      # Saved with v1 save_checkpointables, so v1 handler registry can resolve
      # Baz metadata using stored handler typestr.
      self.assertIsInstance(
          checkpoint_metadata.metadata['baz'], handler_utils.AbstractBaz
      )

    def test_custom_checkpointables(self):
      """Test custom checkpointables are saved and loaded."""
      registry = ocp.handlers.local_registry()
      registry.add(handler_utils.FooHandler)
      registry.add(handler_utils.BarHandler)
      ctx = ocp.Context()
      ctx.checkpointables.registry = registry
      self.enter_context(ctx)
      checkpointables = {
          STATE_CHECKPOINTABLE_KEY: self.pytree,
          'foo': Foo(123, 'hi'),
          'bar': Bar(456, 'bye'),
      }
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save_checkpointables(checkpointer, 0, checkpointables)

      with self.subTest('load'):
        if multihost.is_pathways_backend():
          self.skipTest('Sharding metadata not present in Pathways.')
        loaded = checkpointer.load_checkpointables(0)
        self.assertSameElements(
            loaded.keys(), [STATE_CHECKPOINTABLE_KEY, 'foo', 'bar']
        )
        test_utils.assert_tree_equal(
            self,
            checkpointables[STATE_CHECKPOINTABLE_KEY],
            loaded[STATE_CHECKPOINTABLE_KEY],
        )
        self.assertEqual(checkpointables['foo'], loaded['foo'])
        self.assertEqual(checkpointables['bar'], loaded['bar'])
      with self.subTest('load_with_free_function'):
        if multihost.is_pathways_backend():
          self.skipTest('Sharding metadata not present in Pathways.')
        registry = ocp.handlers.local_registry()
        registry.add(handler_utils.FooHandler, checkpointable_name='foo')
        registry.add(handler_utils.BarHandler, checkpointable_name='bar')
        ctx = ocp.Context()
        ctx.checkpointables.registry = registry
        with ctx:
          loaded = ocp.load_checkpointables(self.directory / '0')
        self.assertSameElements(
            loaded.keys(), [STATE_CHECKPOINTABLE_KEY, 'foo', 'bar']
        )
        test_utils.assert_tree_equal(
            self,
            checkpointables[STATE_CHECKPOINTABLE_KEY],
            loaded[STATE_CHECKPOINTABLE_KEY],
        )
        self.assertEqual(checkpointables['foo'], loaded['foo'])
        self.assertEqual(checkpointables['bar'], loaded['bar'])
      with self.subTest('load_with_abstract_checkpointables'):
        abstract_checkpointables = {
            STATE_CHECKPOINTABLE_KEY: self.abstract_pytree,
            'foo': AbstractFoo(),
            'bar': AbstractBar(),
        }
        loaded = checkpointer.load_checkpointables(0, abstract_checkpointables)
        self.assertSameElements(
            loaded.keys(), [STATE_CHECKPOINTABLE_KEY, 'foo', 'bar']
        )
        test_utils.assert_tree_equal(
            self, self.pytree, loaded[STATE_CHECKPOINTABLE_KEY]
        )
        self.assertEqual(checkpointables['foo'], loaded['foo'])
        self.assertEqual(checkpointables['bar'], loaded['bar'])
      with self.subTest('load_with_abstract_checkpointables_none_values'):
        if multihost.is_pathways_backend():
          self.skipTest('Sharding metadata not present in Pathways.')
        abstract_checkpointables = {
            STATE_CHECKPOINTABLE_KEY: None,
            'foo': None,
            'bar': None,
        }
        loaded = checkpointer.load_checkpointables(0, abstract_checkpointables)
        self.assertSameElements(
            loaded.keys(), [STATE_CHECKPOINTABLE_KEY, 'foo', 'bar']
        )
        test_utils.assert_tree_equal(
            self,
            checkpointables[STATE_CHECKPOINTABLE_KEY],
            loaded[STATE_CHECKPOINTABLE_KEY],
        )
        self.assertEqual(checkpointables['foo'], loaded['foo'])
        self.assertEqual(checkpointables['bar'], loaded['bar'])
      with self.subTest('load_partial'):
        abstract_checkpointables = {
            'foo': None,
        }
        loaded = checkpointer.load_checkpointables(0, abstract_checkpointables)
        self.assertSameElements(loaded.keys(), ['foo'])
        self.assertEqual(checkpointables['foo'], loaded['foo'])

    def test_load_with_switched_abstract_checkpointables(self):
      """Test load with switched abstract checkpointables."""
      registry = ocp.handlers.local_registry()
      registry.add(handler_utils.FooHandler)
      registry.add(handler_utils.BarHandler)
      ctx = ocp.Context()
      ctx.checkpointables.registry = registry
      self.enter_context(ctx)
      checkpointables = {
          STATE_CHECKPOINTABLE_KEY: self.pytree,
          'foo': Foo(123, 'hi'),
          'bar': Bar(456, 'bye'),
      }
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save_checkpointables(checkpointer, 0, checkpointables)

      abstract_checkpointables = {
          'foo': AbstractBar(),
          'bar': AbstractFoo(),
      }
      loaded = checkpointer.load_checkpointables(0, abstract_checkpointables)
      self.assertSameElements(loaded.keys(), ['foo', 'bar'])
      self.assertEqual(Bar(123, 'hi'), loaded['foo'])
      self.assertEqual(Foo(456, 'bye'), loaded['bar'])

    def test_different_custom_checkpointables(self):
      """Test different custom checkpointables are saved and loaded."""
      registry = ocp.handlers.local_registry()
      registry.add(handler_utils.FooHandler)
      registry.add(handler_utils.BarHandler)
      ctx = ocp.Context()
      ctx.checkpointables.registry = registry
      self.enter_context(ctx)
      checkpointer = Checkpointer(self.directory)
      self.enter_context(checkpointer)
      self.save_checkpointables(checkpointer, 0, {'foo': Foo(123, 'hi')})
      checkpointer.save_checkpointables(1, {'bar': Bar(456, 'bye')})

      loaded = checkpointer.load_checkpointables(0)
      self.assertSameElements(loaded.keys(), ['foo'])
      self.assertEqual(Foo(123, 'hi'), loaded['foo'])

      loaded = checkpointer.load_checkpointables(1)
      self.assertSameElements(loaded.keys(), ['bar'])
      self.assertEqual(Bar(456, 'bye'), loaded['bar'])

    def test_custom_save_decision_policy(self):
      save_delta = datetime.timedelta(seconds=0.03)

      class ArbitrarySavePolicy(save_decision_policies.SaveDecisionPolicy):

        def should_save(
            self,
            step: CheckpointMetadata,
            previous_steps: Sequence[CheckpointMetadata],
            *,
            context: save_decision_policies.DecisionContext,
        ) -> bool:
          save_result = False
          is_primary_host = multihost.is_primary_host(
              context.multiprocessing_options.primary_host
          )
          if is_primary_host:
            if not previous_steps:
              save_result = True
            else:
              step_time = step.time
              prev_time = previous_steps[-1].time
              assert step_time is not None and prev_time is not None
              time_delta = step_time - prev_time
              save_result = step.step % 2 == 0 and time_delta >= save_delta
          save_result = bool(
              multihost.broadcast_one_to_all(
                  save_result, is_source=is_primary_host
              )
          )
          return save_result

      checkpointer = Checkpointer(
          self.directory, save_decision_policy=ArbitrarySavePolicy()
      )
      self.enter_context(checkpointer)
      for step in range(0, 30):
        self.save(checkpointer, step, self.pytree)

      self.assertNotEmpty(checkpointer.checkpoints)
      self.assertLess(len(checkpointer.checkpoints), 30)
      checkpointer_metadata = [
          checkpointer.metadata(metadata.step)
          for metadata in checkpointer.checkpoints
      ]
      for i in range(1, len(checkpointer.checkpoints)):
        curr_time = checkpointer_metadata[i].time
        prev_time = checkpointer_metadata[i - 1].time
        assert curr_time is not None and prev_time is not None
        time_delta = curr_time - prev_time
        self.assertGreaterEqual(time_delta, save_delta)

    @parameterized.parameters(
        (None, range(10)),
        (ocp.training.preservation_policies.PreserveAll(), range(10)),
        (preservation_policies.LatestN(3), range(7, 10)),
        (preservation_policies.EveryNSteps(4), [0, 4, 8]),
        (preservation_policies.EveryNSeconds(40), range(0, 10, 2)),
        (
            preservation_policies.AnyPreservationPolicy([
                preservation_policies.LatestN(3),
                preservation_policies.CustomSteps([1, 3, 9]),
            ]),
            [1, 3, 7, 8, 9],
        ),
        (
            preservation_policies.LatestDuration(
                datetime.timedelta(seconds=50)
            ),
            [7, 8, 9],
        ),
    )
    def test_preservation(self, policy, expected_steps):
      num_steps = 10
      checkpointer = Checkpointer(self.directory, preservation_policy=policy)
      for step in range(num_steps):

        class CustomDatetime(datetime.datetime):

          @classmethod
          def now(cls, tz=None):
            return datetime.datetime.fromtimestamp(
                step * 20, tz=tz  # pylint: disable=cell-var-from-loop
            )

        with mock.patch('datetime.datetime', new=CustomDatetime):
          # mock_dt.now.return_value = datetime.datetime.fromtimestamp(
          #     checkpoint_times[step]
          # )
          # mock_dt.fromtimestamp.side_effect = datetime.datetime.fromtimestamp
          # mock_dt.timestamp.return_value = checkpoint_times[step]
          checkpointer.save(step, self.pytree)

      self.assertLen(checkpointer.checkpoints, len(expected_steps))
      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], expected_steps
      )
      self.assertSequenceEqual(
          [c.time for c in checkpointer.checkpoints],
          [
              datetime.datetime.fromtimestamp(
                  step * 20, tz=datetime.timezone.utc
              )
              for step in expected_steps
          ],
      )
      checkpointer.close()

    @parameterized.parameters(
        (
            preservation_policies.BestN(
                get_metric_fn=lambda m: m['accuracy'], n=2
            ),
            [0, 4],
        ),
        (
            preservation_policies.BestN(
                get_metric_fn=lambda m: m['loss'], reverse=True, n=2
            ),
            [0, 1],
        ),
        (
            preservation_policies.BestN(
                get_metric_fn=lambda m: m['accuracy'], n=None
            ),
            range(5),
        ),
        (
            preservation_policies.BestN(
                get_metric_fn=lambda m: m['accuracy'], n=0
            ),
            [],
        ),
    )
    def test_preservation_metrics(self, policy, expected_steps):
      num_steps = 5
      all_metrics = [
          {'loss': 0.3, 'accuracy': 0.8},
          {'loss': 0.2, 'accuracy': 0.6},
          {'loss': 0.8, 'accuracy': 0.2},
          {'loss': 0.9, 'accuracy': 0.3},
          {'loss': 0.4, 'accuracy': 0.9},
      ]
      checkpointer = Checkpointer(self.directory, preservation_policy=policy)
      for step in range(num_steps):
        checkpointer.save(step, self.pytree, metrics=all_metrics[step])

      self.assertLen(checkpointer.checkpoints, len(expected_steps))
      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], expected_steps
      )
      self.assertSequenceEqual(
          [c.metrics for c in checkpointer.checkpoints],
          [all_metrics[step] for step in expected_steps],
      )
      checkpointer.close()

    def test_gcs_deletion_options(self):
      ctx = ocp.Context()
      ctx.deletion.gcs_deletion_options.todelete_full_path = 'trash'
      with ctx:
        checkpointer = Checkpointer(self.directory)
        self.assertEqual(
            checkpointer._manager._options.todelete_full_path, 'trash'
        )


    def test_context_constructor_override(self):
      ctx1 = ocp.Context()
      ctx1.array.saving.use_ocdbt = False
      ctx1.pytree.loading.partial_load = True
      checkpointer = Checkpointer(self.directory, context=ctx1)
      self.enter_context(checkpointer)
      self.save(checkpointer, 0, self.pytree)

      with self.subTest('constructor_override_ocdbt'):
        # Default use_ocdbt is True, so set to False to prove constructor arg is
        # used.
        pytree_dir = self.directory / '0' / STATE_CHECKPOINTABLE_KEY
        self.assertFalse(
            (pytree_dir / 'manifest.ocdbt').exists(),
            f'Expected NO manifest.ocdbt under {pytree_dir}',
        )

      with self.subTest('constructor_override_partial_load'):
        loaded = checkpointer.load(0, self.abstract_pytree)
        test_utils.assert_tree_equal(self, self.pytree, loaded)

        # Test partial load override.
        partial_abstract = {'jax_array': self.abstract_pytree['jax_array']}
        loaded_partial = checkpointer.load(0, partial_abstract)
        expected_pytree = {'jax_array': self.pytree['jax_array']}
        test_utils.assert_tree_equal(self, expected_pytree, loaded_partial)

      with self.subTest('local_context_override'):
        # Override with local context setting use_ocdbt=True
        ctx2 = ocp.Context()
        ctx2.array.saving.use_ocdbt = True
        with ctx2:
          self.save(checkpointer, 1, self.pytree)

        pytree_dir_1 = self.directory / '1' / STATE_CHECKPOINTABLE_KEY
        self.assertTrue(
            (pytree_dir_1 / 'manifest.ocdbt').exists(),
            f'Expected manifest.ocdbt under {pytree_dir_1}',
        )

    @parameterized.named_parameters(
        dict(
            testcase_name='true',
            cleanup_tmp_directories=True,
        ),
        dict(
            testcase_name='false',
            cleanup_tmp_directories=False,
        ),
    )
    def test_cleanup_tmp_directories(self, cleanup_tmp_directories):
      checkpointer = Checkpointer(
          self.directory, cleanup_tmp_directories=cleanup_tmp_directories
      )
      self.assertIs(
          checkpointer._manager._options.cleanup_tmp_directories,
          cleanup_tmp_directories,
      )
      checkpointer.close()

    @parameterized.named_parameters(
        dict(
            testcase_name='true',
            lightweight_initialize=True,
        ),
        dict(
            testcase_name='false',
            lightweight_initialize=False,
        ),
    )
    def test_lightweight_initialize(self, lightweight_initialize):
      with Checkpointer(self.directory) as checkpointer:
        self.save(checkpointer, 0, self.pytree, metrics={'loss': 0.5})

      checkpointer = Checkpointer(
          self.directory, lightweight_initialize=lightweight_initialize
      )
      self.enter_context(checkpointer)
      latest = checkpointer.latest
      assert latest is not None
      self.assertEqual(latest.step, 0)
      if lightweight_initialize:
        # Step metadata is not read, so the time and metrics are unknown.
        self.assertIsNone(latest.time)
        self.assertIsNone(latest.metrics)
      else:
        self.assertIsNotNone(latest.time)
        self.assertDictEqual(latest.metrics, {'loss': 0.5})
      loaded = checkpointer.load(abstract_state=self.abstract_pytree)
      test_utils.assert_tree_equal(self, self.pytree, loaded)

      self.save(checkpointer, 1, self.pytree)
      self.assertSequenceEqual(
          [c.step for c in checkpointer.checkpoints], [0, 1]
      )
      self.assertIsNotNone(checkpointer.checkpoints[1].time)

      # `reload` reads the step metadata.
      checkpointer.reload()
      self.assertIsNotNone(checkpointer.checkpoints[0].time)
      self.assertDictEqual(checkpointer.checkpoints[0].metrics, {'loss': 0.5})

  class DeprecationsTest(parameterized.TestCase):
    """Tests for deprecated aliases on Checkpointer."""

    def setUp(self):
      super().setUp()
      self.directory = '/tmp/dummy_dir'
      self.enter_context(
          mock.patch('orbax.checkpoint.checkpoint_manager.CheckpointManager')
      )
      self.mock_save = self.enter_context(
          mock.patch.object(Checkpointer, 'save')
      )
      self.mock_save_async = self.enter_context(
          mock.patch.object(Checkpointer, 'save_async')
      )
      self.mock_load = self.enter_context(
          mock.patch.object(Checkpointer, 'load')
      )
      self.mock_load_async = self.enter_context(
          mock.patch.object(Checkpointer, 'load_async')
      )
      self.mock_metadata = self.enter_context(
          mock.patch.object(Checkpointer, 'metadata')
      )

    def test_save_pytree(self):
      checkpointer = Checkpointer(self.directory)
      with self.assertWarnsRegex(
          DeprecationWarning,
          'Use `save` instead.',
      ):
        checkpointer.save_pytree(0, 'dummy_state', foo='bar')
      self.mock_save.assert_called_once_with(0, 'dummy_state', foo='bar')

    def test_save_pytree_async(self):
      checkpointer = Checkpointer(self.directory)
      with self.assertWarnsRegex(
          DeprecationWarning,
          'Use `save_async` instead.',
      ):
        checkpointer.save_pytree_async(0, 'dummy_state', foo='bar')
      self.mock_save_async.assert_called_once_with(0, 'dummy_state', foo='bar')

    def test_load_pytree(self):
      checkpointer = Checkpointer(self.directory)
      with self.assertWarnsRegex(
          DeprecationWarning,
          'Use `load` instead.',
      ):
        checkpointer.load_pytree(0, 'dummy_abstract_state', foo='bar')
      self.mock_load.assert_called_once_with(
          0, 'dummy_abstract_state', foo='bar'
      )

    def test_load_pytree_async(self):
      checkpointer = Checkpointer(self.directory)
      with self.assertWarnsRegex(
          DeprecationWarning,
          'Use `load_async` instead.',
      ):
        checkpointer.load_pytree_async(0, 'dummy_abstract_state')
      self.mock_load_async.assert_called_once_with(0, 'dummy_abstract_state')

    def test_pytree_metadata(self):
      checkpointer = Checkpointer(self.directory)
      with self.assertWarnsRegex(
          DeprecationWarning,
          'Use `metadata` instead.',
      ):
        checkpointer.pytree_metadata(0, foo='bar')
      self.mock_metadata.assert_called_once_with(0, foo='bar')
