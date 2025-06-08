import numpy as np
import matplotlib.pyplot as plt
import h5py
import matplotlib as mpl
from matplotlib.colors import LogNorm
from scipy.stats import t
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from gradients_functions import *

import cmasher as cmr

BW = False
if BW:
    plt.rcParams['figure.facecolor'] = 'black'  # Background color of the figure
    plt.rcParams['axes.facecolor']   = 'black'  # Background color of the axes
    plt.rcParams['axes.edgecolor']   = 'white'  # Edge color of the axes
    plt.rcParams['axes.labelcolor']  = 'white'  # Label color of the axes (x and y labels)
    plt.rcParams['xtick.color']      = 'white'  # Color of the x-axis ticks
    plt.rcParams['ytick.color']      = 'white'  # Color of the y-axis ticks
    plt.rcParams['text.color']       = 'white'  # Default text color

save_dir='./figures/'

print('Getting Data...')
print('\t50-1')
grad_51, mass_51, SFRs_51, RSHM_51, RSFR_51, Z_51 = get_info( 
    '../diff_gradients/IllustrisTNG_L35n2160TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t50-2')
grad_TNG, mass_TNG, SFRs_TNG, RSHM_TNG, RSFR_TNG, Z_TNG = get_info( 
    'IllustrisTNG_L35n1080TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t50-3')
grad_EAGLE, mass_EAGLE, SFRs_EAGLE, RSHM_EAGLE, RSFR_EAGLE, Z_EAGLE = get_info( 
    'IllustrisTNG_L35n540TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t100-1')
grad_SIMBA, mass_SIMBA, SFRs_SIMBA, RSHM_SIMBA, RSFR_SIMBA, Z_SIMBA = get_info( 
    'IllustrisTNG_L75n1820TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t100-2')
grad_ILL, mass_ILL, SFRs_ILL, RSHM_ILL, RSFR_ILL, Z_ILL = get_info( 
    'IllustrisTNG_L75n910TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t300-1')
grad_MAG, mass_MAG, SFRs_MAG, RSHM_MAG, RSFR_MAG, Z_MAG = get_info( 
    'IllustrisTNG_L205n2500TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)

print('Reducing Data...')
mean_51, std_up_51, std_down_51, count_51 = summary(grad_51)

mean_TNG, std_up_TNG, std_down_TNG, count_TNG = summary(grad_TNG)

mean_EAGLE, std_up_EAGLE, std_down_EAGLE, count_EAGLE = summary(grad_EAGLE)

mean_SIMBA, std_up_SIMBA, std_down_SIMBA, count_SIMBA = summary(grad_SIMBA)

mean_ILL, std_up_ILL, std_down_ILL, count_ILL = summary(grad_ILL)

mean_MAG, std_up_MAG, std_down_MAG, count_MAG = summary(grad_MAG)

print('Plotting Data...')
fig = plt.figure(figsize=(10,5))
ax = plt.gca()

N = 6
cmap = cmr.get_sub_cmap('cmr.infinity', 0.3, 0.8, N=N)
newcolors = np.linspace(0, 1, N)
col = [ cmap(x) for x in newcolors[::] ]

_51_col     = col[0]
SIMBA_col   = col[1]
TNG_col     = col[2]
MAG_col     = col[3]
ILL_col     = col[4]
EAGLE_col   = col[5]

plot_main( ax, np.arange(0,9)+0.09, mean_51   , std_down_51   , std_up_51   , color=_51_col  , marker='*' )
plot_main( ax, np.arange(0,9)+0.06, mean_TNG  , std_down_TNG  , std_up_TNG  , color=TNG_col  , marker='o' )
plot_main( ax, np.arange(0,9)+0.03, mean_EAGLE, std_down_EAGLE, std_up_EAGLE, color=EAGLE_col, marker='P' )
plot_main( ax, np.arange(0,9)-0.03, mean_ILL  , std_down_ILL  , std_up_ILL  , color=ILL_col  , marker='D' )
plot_main( ax, np.arange(0,9)-0.06, mean_SIMBA, std_down_SIMBA, std_up_SIMBA, color=SIMBA_col, marker='X' )
plot_main( ax, np.arange(0,9)-0.09, mean_MAG  , std_down_MAG  , std_up_MAG  , color=MAG_col  , marker='p' )

ax.set_xlim(-0.5,8.99)
xmin, xmax = ax.get_xlim()

ax.set_xlim(xmax, xmin)
ax.set_ylim(-0.59,0.1)

if BW:
    ax.axhline(0, color='white', linestyle='-', lw=2.5)
else:
    ax.axhline(0, color='k', linestyle=':', lw=2.5, alpha=0.5)

ax.text(0.75, 0.30+0.05, r'${\rm TNG50\!-\!1}$' , color=_51_col  , transform=ax.transAxes, ha='left', va='center')
ax.text(0.75, 0.25+0.05, r'${\rm TNG100\!-\!1}$', color=SIMBA_col, transform=ax.transAxes, ha='left', va='center')
ax.text(0.75, 0.20+0.05, r'${\rm TNG50\!-\!2}$' , color=TNG_col  , transform=ax.transAxes, ha='left', va='center')
ax.text(0.75, 0.15+0.05, r'${\rm TNG300\!-\!1}$', color=MAG_col  , transform=ax.transAxes, ha='left', va='center')
ax.text(0.75, 0.10+0.05, r'${\rm TNG100\!-\!2}$', color=ILL_col  , transform=ax.transAxes, ha='left', va='center')
ax.text(0.75, 0.05+0.05, r'${\rm TNG50\!-\!3}$' , color=EAGLE_col, transform=ax.transAxes, ha='left', va='center')

ax.scatter([0.7375], [0.30+0.05], color=_51_col    ,marker='*', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375], [0.25+0.05], color=SIMBA_col  ,marker='X', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375], [0.20+0.05], color=TNG_col    ,marker='o', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375], [0.15+0.05], color=MAG_col    ,marker='p', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375], [0.10+0.05], color=ILL_col    ,marker='D', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375], [0.05+0.05], color=EAGLE_col  ,marker='P', transform=ax.transAxes, edgecolor='k', s=60)

ax.set_ylabel(r'${\rm Metallicity~Gradient~[dex/kpc]}$')
ax.set_xlabel(r'${\rm Redshift}$')

plt.tight_layout()
print('Saving Plot...')

plt.savefig( 'appendix_A1.pdf', bbox_inches='tight' )
