"""One factor map for the four nested U20 training and evaluation conditions."""
FACTORS = {
    'nominal': (),
    'mf': ('mass','friction'),
    'mfn': ('mass','friction','nail'),
    'mfnq': ('mass','friction','nail','initial_q'),
    'all5': ('mass','friction','nail','initial_q','offsets'),
}
