

SEASONS = {'Spring':('Spring',), 'Summer':('Summer',), 'Autumn':('Autumn',),
           'Spring_Summer':('Spring','Summer'), 'Spring_Autumn':('Spring','Autumn'),
           'Summer_Autumn':('Summer','Autumn'), 'All':('Spring','Summer','Autumn')}
PATCHES = (1,3,5,9)
SEED = 20261102
TRAIN_PER_CLASS = 2000
TEST_N = 200000
INNER_VALID_N = 30000
BATCH = 192
EVAL_BATCH = 256
MAX_EPOCHS = 28
PATIENCE = 5
LR = .001
WEIGHT_DECAY = .0001


def choose_configuration(evaluate):
    """Evaluate (season, patch) via the supplied source-only validation callback.

    The callback returns SelectionF1, SelectionAP, BestEpoch (and optionally
    SelectionBA). Candidates are cached; ties are resolved by AP and then
    original candidate order, as in the experiment.
    """
    tested = {}

    def get(season, patch):
        key = (season, patch)
        if key not in tested:
            tested[key] = evaluate(season, patch)
        return tested[key]

    # Preserve Phase8A evaluation order (including single-factor controls).
    for s in SEASONS:
        get(s, 9)
    for p in PATCHES:
        get('All', p)

    def rank(kv):
        return kv[1]['SelectionF1'], kv[1]['SelectionAP']

    season_best = max(((s, get(s, 9)) for s in SEASONS), key=rank)[0]
    spatial_best = max(((p, get('All', p)) for p in PATCHES), key=rank)[0]
    for p in PATCHES:
        get(season_best, p)
    patch_best = max(((p, get(season_best, p)) for p in PATCHES), key=rank)[0]

    return {
        'Fixed_All_9': ('All', 9),
        'Season_Only': (season_best, 9),
        'Spatial_Only': ('All', spatial_best),
        'Sequential_Joint': (season_best, patch_best),
    }, tested


def split_source_windows(windows, target):
    """Hold out the last available source window for internal validation."""
    if target not in windows or len(set(windows)) != len(windows) or len(windows) < 3:
        raise ValueError('Expected distinct windows and a valid target.')
    sources = [w for w in windows if w != target]
    return sources[:-1], sources[-1], sources
