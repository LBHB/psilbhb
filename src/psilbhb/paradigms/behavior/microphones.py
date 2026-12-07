'''
The microphones a paradigm records and plots, which depend on the booth:
weasel has two, badger one. psi fails on an input a sink or plot names but
the IO does not have, so the paradigms ask for what the IO has.
'''

#: The microphone inputs the behavior paradigms record, as the IO manifests
#: (config/psi/io) name them.
MICROPHONE_INPUTS = ['microphone', 'microphone_2']

#: Plot colors of the microphones, in order.
COLORS = ['pink', 'green', 'cyan', 'orange']


def microphone_color(i):
    '''
    Plot color of the `i`-th microphone. Repeats once there are more
    microphones than `COLORS` (e.g., the keyboard IO's three microphone
    channels).
    '''
    return COLORS[i % len(COLORS)]


def microphone_inputs(controller):
    '''
    Those of `MICROPHONE_INPUTS` the IO has.
    '''
    found = []
    for name in MICROPHONE_INPUTS:
        try:
            controller.get_input(name)
        except KeyError:
            continue
        found.append(name)
    return found


def microphone_channels(controller):
    '''
    The IO's microphone channels (analog inputs named for a microphone),
    which the passive paradigms record.
    '''
    channels = controller.get_channels(mode='analog', direction='input',
                                       active=False)
    return [c.name for c in channels if 'microphone' in c.name]


def check_microphones(workbench, manifest):
    '''
    Set the manifest's `microphones` (inputs) and `microphone_channels`
    from the IO, and rebuild the plots, which show one per microphone.

    Called once the controller has loaded the IO (deferred from the
    manifest's `initialized`).
    '''
    controller = workbench.get_plugin('psi.controller')
    manifest.microphones = microphone_inputs(controller)
    manifest.microphone_channels = microphone_channels(controller)
    workbench.get_plugin('psi.data')._refresh_plots()
