import numpy as np
import matplotlib.pyplot as plt
import h5py
import matplotlib as mpl
from matplotlib.colors import LogNorm
from scipy.stats import t
import matplotlib.patheffects as PathEffects
import cmasher as cmr

from gradients_data import (
    plot_all
)
from gradients_functions import (
    get_info, plot_main, summary
)

save_dir='./figures/'

print('Getting Data...')
print('\tTNG')
grad_TNG, mass_TNG, SFRs_TNG, RSHM_TNG, RSFR_TNG, Z_TNG = get_info( 
    '../diff_gradients/IllustrisTNG_L35n2160TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tEAGLE')
grad_EAGLE, mass_EAGLE, SFRs_EAGLE, RSHM_EAGLE, RSFR_EAGLE, Z_EAGLE = get_info( 
    '../diff_gradients/Eagle_L68n1504FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tSIMBA')
grad_SIMBA, mass_SIMBA, SFRs_SIMBA, RSHM_SIMBA, RSFR_SIMBA, Z_SIMBA = get_info( 
    '../diff_gradients/Simba_L50n512FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tIllustris')
grad_ILL, mass_ILL, SFRs_ILL, RSHM_ILL, RSFR_ILL, Z_ILL = get_info( 
    '../diff_gradients/Illustris_L75n1820FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)


print('Reducing Data...')
mean_TNG, std_up_TNG, std_down_TNG, count_TNG = summary(grad_TNG)

mean_EAGLE, std_up_EAGLE, std_down_EAGLE, count_EAGLE = summary(grad_EAGLE)

mean_SIMBA, std_up_SIMBA, std_down_SIMBA, count_SIMBA = summary(grad_SIMBA)

mean_ILL, std_up_ILL, std_down_ILL, count_ILL = summary(grad_ILL)

print('Plotting Data...')
fig, axs = plt.subplots(2,1,figsize=(10,6),gridspec_kw={'height_ratios':[1,0.25]}, sharex=True)
ax = axs[0]
ax_small = axs[1]

N = 5
cmap = cmr.get_sub_cmap('cmr.copper', 0.3, 0.8, N=N)
newcolors = np.linspace(0, 1, N)
col = [ cmap(x) for x in newcolors[::] ]

EAGLE_col   = col[0]
ILL_col     = col[1]
TNG_col     = col[2]
SIMBA_col   = col[3]

np.save('./npy_data/EAGLE/median_grad.npy'         ,    mean_EAGLE)
np.save('./npy_data/EAGLE/16th_percentile_grad.npy',std_down_EAGLE)
np.save('./npy_data/EAGLE/84th_percentile_grad.npy',  std_up_EAGLE)

np.save('./npy_data/SIMBA/median_grad.npy'         ,    mean_SIMBA)
np.save('./npy_data/SIMBA/16th_percentile_grad.npy',std_down_SIMBA)
np.save('./npy_data/SIMBA/84th_percentile_grad.npy',  std_up_SIMBA)

np.save('./npy_data/TNG/median_grad.npy'         ,    mean_TNG)
np.save('./npy_data/TNG/16th_percentile_grad.npy',std_down_TNG)
np.save('./npy_data/TNG/84th_percentile_grad.npy',  std_up_TNG)

np.save('./npy_data/Illustris/median_grad.npy'         ,    mean_ILL)
np.save('./npy_data/Illustris/16th_percentile_grad.npy',std_down_ILL)
np.save('./npy_data/Illustris/84th_percentile_grad.npy',  std_up_ILL)

plot_main( ax, np.arange(0,9)+0.08, mean_EAGLE, std_down_EAGLE, std_up_EAGLE, color=EAGLE_col, marker='P' )
plot_main( ax, np.arange(0,9)+0.04, mean_ILL  , std_down_ILL  , std_up_ILL  , color=ILL_col  , marker='D' )
plot_main( ax, np.arange(0,9)-0.04, mean_TNG  , std_down_TNG  , std_up_TNG  , color=TNG_col  , marker='o' )
plot_main( ax, np.arange(0,9)-0.08, mean_SIMBA, std_down_SIMBA, std_up_SIMBA, color=SIMBA_col, marker='X' )

plot_range = np.linspace(0, 10)
neg1 = -0.01*plot_range - 0.05
neg2 = -0.02*plot_range - 0.05
neg3 = -0.03*plot_range - 0.05
neg4 = -0.04*plot_range - 0.05
neg5 = -0.05*plot_range - 0.05

ax.plot(plot_range, neg1, color='k', lw=2, ls='--', alpha=0.66)
ax.plot(plot_range, neg2, color='k', lw=2, ls='--', alpha=0.66)
ax.plot(plot_range, neg3, color='k', lw=2, ls='--', alpha=0.66)
ax.plot(plot_range, neg4, color='k', lw=2, ls='--', alpha=0.66)
ax.plot(plot_range, neg5, color='k', lw=2, ls='--', alpha=0.66)

ax.text(9.4,-0.130,r'$-0.01~{\rm dex/kpc/}\Delta z$', fontsize=10, rotation=2  , color='k', zorder=-1)
ax.text(9.4,-0.222,r'$-0.02~{\rm dex/kpc/}\Delta z$', fontsize=10, rotation=4.5, color='k', zorder=-1)
ax.text(9.4,-0.315,r'$-0.03~{\rm dex/kpc/}\Delta z$', fontsize=10, rotation=7.5, color='k', zorder=-1)
ax.text(9.4,-0.410,r'$-0.04~{\rm dex/kpc/}\Delta z$', fontsize=10, rotation=10 , color='k', zorder=-1)
ax.text(9.4,-0.500,r'$-0.05~{\rm dex/kpc/}\Delta z$', fontsize=10, rotation=12 , color='k', zorder=-1)

ax.set_ylabel(r'${\rm Metallicity~Gradient~[dex/kpc]}$')

ax.set_xlim(-0.5,9.5)
xmin, xmax = ax.get_xlim()

ax.set_xlim(xmax, xmin)
ax.set_ylim(-0.59,0.399)

ax.axhline(0, color='k', linestyle=':', lw=2.5, alpha=0.5)

ax.text(0.75+0.105, 0.20+0.06, r'$\textbf{\rm EAGLE}$'    , color=EAGLE_col, transform=ax.transAxes, ha='left', va='center')
ax.text(0.75+0.105, 0.15+0.06, r'$\textbf{\rm Illustris}$', color=ILL_col  , transform=ax.transAxes, ha='left', va='center')
ax.text(0.75+0.105, 0.10+0.06, r'$\textbf{\rm TNG}$'      , color=TNG_col  , transform=ax.transAxes, ha='left', va='center')
ax.text(0.75+0.105, 0.05+0.06, r'$\textbf{\rm SIMBA}$'    , color=SIMBA_col, transform=ax.transAxes, ha='left', va='center')
ax.text(0.75+0.105, 0.00+0.06, r'$\textbf{\rm Observations}$', color='gray', transform=ax.transAxes, ha='left', va='center')

ax.scatter([0.7375+0.105], [0.20+0.061], color=EAGLE_col  ,marker='P', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375+0.105], [0.15+0.061], color=ILL_col    ,marker='D', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375+0.105], [0.10+0.061], color=TNG_col    ,marker='o', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375+0.105], [0.05+0.061], color=SIMBA_col  ,marker='X', transform=ax.transAxes, edgecolor='k', s=60)
ax.scatter([0.7375+0.105], [0.00+0.061], edgecolor='gray' ,color='white',marker='s', s=60, transform=ax.transAxes)

plot_all(ax)

up_TNG     = std_up_TNG  
up_EAGLE   = std_up_EAGLE
up_SIMBA   = std_up_SIMBA
up_ILL     = std_up_ILL  
down_TNG   = std_down_TNG  
down_EAGLE = std_down_EAGLE
down_SIMBA = std_down_SIMBA
down_ILL   = std_down_ILL  

ax_small.scatter(np.arange(0,9)+0.08 , np.abs(down_TNG   - up_TNG  ), color=TNG_col  , marker='o', edgecolors='k', s=60)
ax_small.scatter(np.arange(0,9)+0.04 , np.abs(down_EAGLE - up_EAGLE), color=EAGLE_col, marker='P', edgecolors='k', s=60)
ax_small.scatter(np.arange(0,9)-0.04 , np.abs(down_SIMBA - up_SIMBA), color=SIMBA_col, marker='X', edgecolors='k', s=60)
ax_small.scatter(np.arange(0,9)-0.08 , np.abs(down_ILL   - up_ILL  ), color=ILL_col  , marker='D', edgecolors='k', s=60)

ax_small.set_ylabel(r'${\rm Scatter}$')
ax_small.set_xlabel(r'${\rm Redshift}$')

ax_small.set_ylim(-0.1, 0.41)
ax_small.axhline(0.0, color='k', lw=2.5)

print('Saving Plot...')
plt.tight_layout()
plt.subplots_adjust(hspace=0.0)
plt.savefig( 'Figure2.pdf', bbox_inches='tight' )
