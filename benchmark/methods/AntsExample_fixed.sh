#!/bin/bash
# PATCHED for modern ANTs (>=2.4): bracket arguments must be single whitespace-free
# tokens. The stock MONSTR AntsExample.sh puts spaces inside [...] which ANTs 2.5+
# rejects with "Invalid command line flags found! Aborting execution.", silently
# breaking every atlas registration. Only the antsRegistration/antsApplyTransforms
# command lines were tightened; algorithm and parameters are unchanged.
if [ $# -lt "4" ]; then
echo "Usage: $0 fixed.nii moving.nii mysetting registeredvolume.nii numcpu"
exit 1
fi
f=$1 ; m=$2
mysetting=$3
outvol=$4
numcpu=$5

dim=3
if [ x"$numcpu" == "x" ];then
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=12
else
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$numcpu
fi
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS

if [ -f "$outvol" ] || [ -f "$outvol".gz ];then
    echo "The output volume ( $outvol ) exists. I will not overwrite. Exiting."
    exit 1
fi

FSLOUTPUTTYPE=NIFTI
prefix=`remove_ext $outvol`
reg=antsRegistration

if [[ $mysetting == "fastfortesting" ]] ; then
  its=100x50x25
  percentage=0.1
  syn="100x1x0,0.0001,4"
elif   [[ $mysetting == "forproduction" ]] ; then
  its=1000x1000x1000
  percentage=0.3
  syn="100x100x50,0.00001,5"
elif [[ $mysetting == "fast" ]] ; then
  its=100x100x100
  percentage=0.3
  syn="20x20x10,0.00001,5"
else
  echo "ERROR: setting must be forproduction, fast, or fastfortesting."
  exit 1
fi
START=$(date +%s)

# NOTE: every [...] below is a single token with NO internal spaces.
# The stock MONSTR command also passes "-l 1" (old --use-estimate-learning-rate-once
# with a value); ANTs 2.5+ rejects it ("Invalid flag provided l"). Learning-rate
# estimation is default now, so -l is simply dropped.
$reg -d $dim -r [$f,$m,1] \
  -m mattes[$f,$m,1,32,regular,$percentage] -t translation[0.1] -c [$its,1.e-8,20] -s 4x2x1vox -f 6x4x2 \
  -m mattes[$f,$m,1,32,regular,$percentage] -t rigid[0.1] -c [$its,1.e-8,20] -s 4x2x1vox -f 3x2x1 \
  -m mattes[$f,$m,1,32,regular,$percentage] -t affine[0.1] -c [$its,1.e-8,20] -s 4x2x1vox -f 3x2x1 \
  -m mattes[$f,$m,0.5,32] -m cc[$f,$m,0.5,4] -t SyN[.20,3,0] -c [$syn] -s 1x0.5x0vox -f 4x2x1 -u 1 -z 1 \
  -o [${prefix}] -v 0 --float

antsApplyTransforms -d $dim -i $m -r $f -o ${prefix}.nii -n BSpline -f 0 -v 1 -t "$prefix"1Warp.nii.gz -t "$prefix"0GenericAffine.mat
fslmaths $outvol -thr 0 $outvol

END=$(date +%s)
DIFF=$(( $END - $START ))
((sec=DIFF%60, DIFF/=60, min=DIFF%60, hrs=DIFF/60))
echo "ANTS deformable registration took $hrs HRS $min MIN $sec SEC"
