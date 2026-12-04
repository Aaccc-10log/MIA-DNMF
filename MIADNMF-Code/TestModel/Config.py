DEFAULT_CONFIG = dict(data='karate', seed=42, times=5, epochs=400,
                      learning_rate=0.005, weight_decay=0., warmup_epochs=50,
                      pre_iterations=100, mode='community', diffusion_steps=2, diffusion_type='fixed',
                      alpha=0.3, rho=0.1, detach=True, lambda_diff=0.,
                      lambda_mod=0., lambda_reg=0., lambda_proto=0., proto_temperature=0.2, stats_strength=0.0, stats_hidden=16, eps=1e-8, print_interval=50)

DATASET_CONFIG = {
    'karate': [16, 8], 'polbooks': [32, 16], 'football': [64, 16],
    'texas': [64, 16], 'cornell': [64, 16], 'washington': [64, 16],
    'wisconsin': [64, 16], 'gene': [64, 16], 'cora': [256, 64],
    'citeseer': [256, 64], 'bzr': [256, 64],
}


def get_config(data):
    return {**DEFAULT_CONFIG, 'data': data,
            'hidden_layers': DATASET_CONFIG.get(data.lower(), [64, 16]).copy()}
