"""Paper configurations are immutable; smoke overrides are rendered separately."""
import re
import yaml


def smoke_config(text, method, steps=20, rays=32):
    if steps < 2 or rays < 1:
        raise ValueError('Smoke steps >= 2 and ray batch >= 1 are required')
    if method == 'angelo':
        obj = yaml.safe_load(text)
        obj['trainer'].update(max_steps=steps, log_every_n_steps=1,
            num_sanity_val_steps=0, val_check_interval=100000000,
            limit_val_batches=1, enable_progress_bar=True, progress_refresh_rate=1)
        obj['checkpoint']['every_n_train_steps'] = steps
        obj['model'].update(train_num_rays=rays, max_train_num_rays=rays, ray_chunk=64)
        obj['dataset']['num_workers'] = 0
        obj['test_after_train'] = False
        return yaml.safe_dump(obj, sort_keys=False)
    changes = {'max_steps': steps + 1 if method == 'nerf' else steps,
               'steps_til_checkpoint' if method == 'nerf' else 'steps_till_checkpoint': steps}
    if method == 'nerf':
        changes.update(num_rays_per_batch=rays, test_chunk_size=64)
    else:
        changes.update(init_batch_size=rays, target_sample_batch_size=rays * 1024,
                       summary_freq=steps, summary='False', num_workers=0)
    for key, value in changes.items():
        pattern = rf'(?m)^{re.escape(key)}\s*=.*$'
        if re.search(pattern, text):text = re.sub(pattern, f'{key} = {value}', text)
        else:text += f'\n{key} = {value}\n'
    return text
