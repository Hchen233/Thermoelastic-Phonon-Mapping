"""Recreate the saved Figure 6 section geometry and observations."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, label, binary_dilation
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/regenerated_section'
OUT.mkdir(parents=True,exist_ok=True)
SEED=20261008

def remove_islands(values,max_area=9):
    result=values.copy();valid=result>=0
    for _ in range(4):
        snapshot=result.copy();replacements=[]
        for k in range(13):
            components,_=label(snapshot==k,np.ones((3,3),int))
            sizes=np.bincount(components.ravel())
            for component in np.flatnonzero((sizes>0)&(sizes<=max_area)):
                if component==0:continue
                area=components==component
                ring=binary_dilation(area,np.ones((3,3),bool))&~area&valid
                neighbours=snapshot[ring];neighbours=neighbours[neighbours!=k]
                if len(neighbours):replacements.append((area,int(np.bincount(neighbours,minlength=13).argmax())))
        if not replacements:break
        for area,k in replacements:result[area]=k
    return result

data=dict(np.load(ROOT/'data/marmousi13.npz',allow_pickle=False))
spatial=dict(np.load(ROOT/'data/section_geometry.npz'))
rock=spatial['rock_mask'];classes=data['classes'];old_labels=data['section_labels']
# Fixed geometry: rock-normalized Gaussian Vp field, equal-volume quantile strata.
# The class order is inherited from the source dataset, not learned from predictions.
sigma=(3.,6.)
mass=gaussian_filter(rock.astype(float),sigma,mode='nearest')
stratigraphy=gaussian_filter(np.where(rock,spatial['vp_m_s'],0.),sigma,mode='nearest')/np.maximum(mass,1e-12)
thresholds=np.quantile(stratigraphy[rock],np.arange(1,13)/13)
new_grid=np.full(rock.shape,-1,np.int16)
new_grid[rock]=np.digitize(stratigraphy[rock],thresholds).astype(np.int16)
before_islands=new_grid.copy();new_grid=remove_islands(new_grid)
new_labels=new_grid[rock]

# Fit a class-conditional log-residual model on ORIGINAL LEFT CALIBRATION ONLY.
# The observed residual is represented by 4 coefficients per channel plus a
# pointwise remainder. This retains original class-specific bias and covariance.
design=np.linalg.pinv(data['design_pinv'])
cal=data['calibration_mask'];test=data['test_mask']
left_log_residual=np.log(data['section_curves'][cal]/data['clean_curves'][old_labels[cal]])
coeff=np.einsum('kp,npc->nkc',data['design_pinv'],left_log_residual)
remainder=left_log_residual-np.einsum('pk,nkc->npc',design,coeff)
flat=coeff.reshape(len(coeff),12)
means=[];covariances=[];point_stds=[]
for k in range(13):
    m=old_labels[cal]==k
    means.append(flat[m].mean(0));covariances.append(np.cov(flat[m],rowvar=False))
    point_stds.append(np.sqrt(np.mean(remainder[m]**2,axis=(0,1))))
means=np.asarray(means);covariances=np.asarray(covariances);point_stds=np.asarray(point_stds)
rng=np.random.default_rng(SEED)
synthetic_coeff=np.empty((int(rock.sum()),12))
spatial_variance_fraction=.85
# Noise is generated separately in each partition, so fields do not cross the split.
full_index=np.full(rock.shape,-1,int);full_index[rock]=np.arange(rock.sum())
for partition,columns in [('calibration',spatial['x_km']<8.5),('test',spatial['x_km']>=8.5)]:
    mask=rock[:,columns];labels=new_grid[:,columns];idx=full_index[:,columns]
    for k in range(13):
        white=rng.normal(size=(*mask.shape,12))
        smooth=gaussian_filter(white,(1.5,3.,0.),mode='reflect')
        smooth=(smooth-smooth[mask].mean(0))/np.maximum(smooth[mask].std(0),1e-10)
        independent=rng.normal(size=white.shape)
        latent=np.sqrt(spatial_variance_fraction)*smooth+np.sqrt(1-spatial_variance_fraction)*independent
        eig,vec=np.linalg.eigh(covariances[k])
        root=vec@np.diag(np.sqrt(np.maximum(eig,1e-12)))
        selected=mask&(labels==k)
        synthetic_coeff[idx[selected]]=means[k]+latent[selected]@root.T
local_noise=rng.normal(size=data['section_curves'].shape)*point_stds[new_labels,None,:]
log_noise=np.einsum('pk,nkc->npc',design,synthetic_coeff.reshape(-1,4,3))+local_noise
observations=(data['clean_curves'][new_labels]*np.exp(log_noise)).astype(np.float32)
new_data=dict(data);new_data['section_labels']=new_labels;new_data['section_curves']=observations
np.savez_compressed(OUT/'marmousi13_continuous.npz',**new_data)
new_spatial=dict(spatial);new_spatial['labels']=new_grid
np.savez_compressed(OUT/'spatial_mapping_source.npz',**new_spatial)
np.savez_compressed(OUT/'generative_parameters.npz',smoothed_vp=stratigraphy,
    geometry_thresholds=thresholds,log_residual_mean=means,log_residual_covariance=covariances,
    point_noise_std=point_stds,design=design,noise_coefficients=synthetic_coeff)
