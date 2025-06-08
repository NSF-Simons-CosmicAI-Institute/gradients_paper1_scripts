import numpy as np
import matplotlib as mpl
mpl.use('agg')

import matplotlib.pyplot as plt

from make_map_fig import (
    tng, z_to_snap_TNG,
    fs_large, fs_small
)

heights = [0.25,1,1.25]
widths  = [1,1]
gs_kw = dict(width_ratios=widths, height_ratios=heights)
fig, axs = plt.subplots( 3, 2, figsize=(8, 12), gridspec_kw=gs_kw )

#### Figure 1 ####
same_z = True
redshift = 5.0
TNG_galaxy_ID   = 6099
##################

if same_z:
    redshift_TNG = redshift
    redshift_FIRE = redshift

#### TNG ####
gs = axs[2, 0].get_gridspec()
# remove the underlying axes
for ax in axs[2:, 1]:
    ax.axis('off')
    ax.remove()
axbig_TNG = fig.add_subplot(gs[2, 0:2])

print('TNG')
tng(z_to_snap_TNG[int(redshift_TNG)], TNG_galaxy_ID, axs[1,0], axs[1,1], axbig_TNG, fig, redshift_TNG)
axbig_TNG.set_xlim(0,13)
axbig_TNG.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(6))
############


axs[0,0].text( 0.5,0.4, r'$\Sigma_{\rm gas}~[M_\odot/{\rm kpc}^2]$', transform=axs[0,0].transAxes, ha='center',
               fontsize=fs_large-2)

axs[0,1].text( 0.5,0.4, r'$\log({\rm O/H}) + 12~[{\rm dex}]$', transform=axs[0,1].transAxes, ha='center',
               fontsize=fs_large-2)

for ax in axs[0,:]:
    ax.axis('off')

for ax in [axs[2,0]]:
    ax.axis('off')

for ax in axs[1,:]:
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()

axs[1,0].text( 0.025, 0.9, r'${\rm TNG}$'  , transform=axs[1,0].transAxes,
              color='white', ha='left', fontsize=fs_small+2 )
axs[1,0].text( 0.975, 0.02 , r'${\rm Gas~Mass}$', transform=axs[1,0].transAxes,
              color='white', fontsize=fs_small+2, ha='right' )
axs[1,1].text( 0.025, 0.9, r'${\rm TNG}$'  , transform=axs[1,1].transAxes,
              color='white', ha='left', fontsize=fs_small+2 )
axs[1,1].text( 0.975, 0.02 , r'${\rm Metallicity}$', transform=axs[1,1].transAxes,
              color='white', fontsize=fs_small+2, ha='right' )

plt.subplots_adjust( wspace=0.1, hspace=-0.1 )
plt.savefig( './figures/' + 'Figure1.pdf',bbox_inches='tight' )
