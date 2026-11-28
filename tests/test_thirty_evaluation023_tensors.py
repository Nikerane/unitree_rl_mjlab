"""Real CPU tensor fixtures only; actual checkpoint loads and model calls denied."""
from collections import OrderedDict, UserDict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
W=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(W/'scripts'),str(W/'tests'),str(W)]
import torch
from test_thirty_evaluation023_records import bound_for
from z1_thirty_evaluation023 import records


class TensorTests(unittest.TestCase):
    def test_actor43_and_current43_event47_all_finite_mapping_states(self):
        with patch.object(torch,'load',side_effect=AssertionError('real checkpoints forbidden')), patch.object(torch.nn.Module,'__call__',side_effect=AssertionError('model forward forbidden')):
            for index in (0,1,28,29,48,49):
                record=records.record_for_binding(bound_for(index),'b'*64)
                state=lambda width,actor:OrderedDict((key,torch.zeros(shape,dtype=torch.float32,device='cpu')) for key,shape in records.expected_state_shapes(width,actor).items())
                payload=UserDict(iter=record['checkpoint_label'],infos={'env_state':{'common_step_counter':record['common_step_counter']},'impact_speed_contract':record['impact_speed_contract']},actor_state_dict=state(43,True),critic_state_dict=state(record['impact_speed_contract']['observation_widths']['critic'],False))
                self.assertEqual(records.validate_payload(payload,record)['status'],'PASS_PAYLOAD_ONLY_NOT_AUTHORITY')
                payload['critic_state_dict']['mlp.0.weight'][0,0]=float('nan')
                with self.assertRaisesRegex(ValueError,'nonfinite'):records.validate_payload(payload,record)
        self.assertFalse(any(n=='mjlab' or n.startswith(('mjlab.','src.')) for n in sys.modules))

if __name__=='__main__':unittest.main()
