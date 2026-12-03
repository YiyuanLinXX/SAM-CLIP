"""Portable export omits private paths and preserves tensor state."""
import unittest
import torch
from utils.checkpoint import portable_payload, restore_task


class CheckpointTest(unittest.TestCase):
    def test_export_omits_paths_and_preserves_prediction(self):
        model = torch.nn.BatchNorm1d(2).eval()
        config = {'architecture':'wb_samclip_teacher_v1','class_id':'custom',
                  'task_config':{'enabled':True,'class_id':'custom','dataset':'private',
                    'sam_prompts':['a','b'],'clip_positive':['a'],'clip_negative':['b']},
                  'foundation':{k:{'path':'/private/weights','sha256':'a'*64} for k in ('sam3','clip','rgb')},
                  'data':'/private/data','splits':{'train':['private-name']}}
        state={'config':config,'trainable':{n:p.detach().clone() for n,p in model.named_parameters()},
               'buffers':{n:p.detach().clone() for n,p in model.named_buffers()},'threshold':.4,'selected':12}
        payload=portable_payload(state)
        self.assertNotIn('private',repr({k:v for k,v in payload.items() if k not in ('trainable','buffers')}))
        expected=model(torch.ones(2,2))
        with torch.no_grad():model.weight.zero_();model.running_mean.add_(2)
        restore_task(model,payload)
        torch.testing.assert_close(model(torch.ones(2,2)),expected)
        self.assertEqual(payload['global_weight'],.25)
        self.assertIs(portable_payload(payload),payload)

    def test_restore_rejects_missing_keys(self):
        model=torch.nn.Linear(2,1)
        with self.assertRaisesRegex(ValueError,'keys differ'):
            restore_task(model,{'trainable':{},'buffers':{}})


if __name__=='__main__':unittest.main()
