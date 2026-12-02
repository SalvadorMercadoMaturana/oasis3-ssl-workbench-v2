"""Data: from the course LMDB to the tensors an encoder sees.

The 3D cube pipeline (every campaign since October), in order:

========================  ===========================================================
``paths``                 where the data lives (``OASIS3_*`` environment variables)
``clinical``              clinical CSV -> sessions with subject, group (AD/HC/other)
``splits``                split manifests: read and validated, or drawn (scripts)
``lmdb_store``            read-only access to the LMDB volumes
``normalization``         MRI intensities -> [0, 1] (p1-p99 of the brain voxels)
``cubes``                 ingestion: hippocampal / ROI cubes cut once into a cache
``views3d``               augmentations: SSL views and probe input of a cube
``torchio_artifacts``     acquisition artifacts (TorchIO) used by the views
``gpu_augment``           elastic deformation on the GPU (deferred views)
``roi3d``                 Dataset + LightningDataModule over the cube cache
========================  ===========================================================

Earlier routes, kept runnable: 2D slices (``slices_lmdb``, ``slices_nifti`` with the views
of ``views2d``) and the discarded whole-brain planes (``brain2d``).

Import the module you need (``from t5_ssl.data.cubes import crop_cubes``). This package
imports nothing itself, so the torch-free modules (``clinical``, ``splits``,
``normalization``, ``cubes``) also work without the training stack.
"""
