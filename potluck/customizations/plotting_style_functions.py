def apply_custom_spectral_ticks(axis):
    from matplotlib.ticker import MultipleLocator

    axis.xaxis.set_major_locator(MultipleLocator(0.1))
    axis.xaxis.set_minor_locator(MultipleLocator(0.01))
    axis.yaxis.set_major_locator(MultipleLocator(1))
    axis.yaxis.set_minor_locator(MultipleLocator(0.1))
