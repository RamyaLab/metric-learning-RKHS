#!/bin/bash

# have job exit if any command returns with non-zero exit status (aka failure)
set -e

# copy the environment tarball
cp /staging/ychen878/rkhs.tar.gz .

# replace env-name on the right hand side of this line with the name of your conda environment
ENVNAME=rkhs
# if you need the environment directory to be named something other than the environment name, change this line
export ENVDIR=$ENVNAME

# these lines handle setting up the environment; you shouldn't have to modify them
export PATH
mkdir $ENVDIR
tar -xzf $ENVNAME.tar.gz -C $ENVDIR
. $ENVDIR/bin/activate

rm rkhs.tar.gz

# replace the , from $1 to space
ARG=$(echo $1 | tr ',' ' ')

if [ -d ~/mosek ]; then
    echo "mosek directory exists"
    ls ~/mosek
else
    echo "mosek directory does not exist"
    mkdir ~/mosek
fi

python3 run_tatli_new.py $ARG
