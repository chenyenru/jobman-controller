import json
from pathlib import Path
import subprocess
import unittest
from gemma_v6e32_train_entry import validate_config

ROOT=Path(__file__).parent


def recipe():
    text=(ROOT/'run_nonpathways.sh').read_text()
    body=text[text.index('topology_args=()'):text.index('\nif test -n "$hf_token_file";',text.index('topology_args=()'))]
    command='''set -eu
config_name=rl_gsm8k_gemma4_26b_a4b_base_start.yml
total_device_count=32
GEMMA_V6E32_SMOKE=1
'''+body+'''\nprintf '%s\\n' "train_micro_batch_size=$train_micro_batch_size" "${topology_args[@]}"\n'''
    values=subprocess.run(['bash','-c',command],check=True,capture_output=True,text=True).stdout.splitlines()
    config=json.loads((ROOT/'host-offload-validation/runtime-resolved-config.r6.json').read_text())
    for line in values:
        key,value=line.split('=',1)
        try:value=json.loads(value)
        except json.JSONDecodeError:pass
        config[key]=value
    config['load_parameters_path']='gs://rebecca_central1/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1/0/items'
    config['base_output_directory']='gs://rebecca_central1/afterpretraining/grpo-gsm8k/smoke/v6e32'
    return config


class SmokeTest(unittest.TestCase):
    def test_actual_shell_overrides_pass(self):
        config=recipe();validate_config(config,32,32)
        self.assertEqual(config['train_micro_batch_size']*8,16)
        self.assertEqual(config['batch_size']//config['train_micro_batch_size'],16)

    def test_regressions_fail_before_restore(self):
        config=recipe()
        for key,value in [('train_micro_batch_size',1),('max_target_length',2560),
                          ('use_weight_converter',True),('vllm_num_gpu_blocks_override',256),
                          ('num_batches',233),('load_parameters_path','gs://rebecca_east5/wrong')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_config(dict(config,**{key:value}),32,32)
        with self.assertRaises(ValueError):validate_config(config,8,8)

    def test_existing_v6e8_recipe_unchanged(self):
        outputs=[]
        for path in [ROOT/'v6e32-smoke-validation/run_nonpathways.before.sh', ROOT/'run_nonpathways.sh']:
            text=path.read_text()
            body=text[text.index('topology_args=()'):text.index('\nif test -n "$hf_token_file";',text.index('topology_args=()'))]
            command='config_name=rl_gsm8k_gemma4_26b_a4b_base_start.yml; total_device_count=8; GEMMA_V6E32_SMOKE=0; '+body+'\nprintf "%s\\n" "$train_micro_batch_size" "${topology_args[@]}"'
            outputs.append(subprocess.run(['bash','-c',command],check=True,capture_output=True,text=True).stdout)
        self.assertEqual(*outputs)

    def test_entry_and_shell_parse(self):
        compile((ROOT/'gemma_v6e32_train_entry.py').read_text(),'entry','exec')
        subprocess.run(['bash','-n',str(ROOT/'run_nonpathways.sh')],check=True)


if __name__=='__main__':unittest.main()
