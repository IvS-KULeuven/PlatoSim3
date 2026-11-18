#!/usr/bin/env python3

"""
Run the PLATOnium functions in parallel (CPUs).
"""

# Python standard
import os
import shutil
import random
import argparse
import datetime
from pathlib import Path

# PlatoSim standard
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PLATOnium standard
from pqdm.processes import pqdm 

# PlatoSim imports
import platosim.utilities as ut
from platosim.utilities import errorcode
from platosim.slurm import getParamFile

#==============================================================#
#                   HIGH PERFORMANCE COMPUTING                 #
#==============================================================#

class HPC(object):
    """Class for parallisation of PLATOnium functions.
    """
    def __init__(self, project, cpus=6, backend='threading'):

        # Global variables
        self.cpus    = cpus
        self.backend = backend
        self.project = project        

        # Absolute pwd path
        self.path = Path(__file__).parent.resolve()
        self.idir = self.path.joinpath(os.getenv('PLATO_PROJECT_HOME'), 'inputfiles')
        self.pdir = self.path.joinpath(os.getenv('PLATO_WORKDIR'), project)
        self.vdir = self.pdir / 'varsource'

        # Software
        simpath = os.getenv('PLATO_PROJECT_HOME') + '/python/platosim/platonium/'
        self.VARSIM    = simpath + 'varsim.py'
        self.PLATONIUM = simpath + 'platonium.py'


    #--------------------------------------------------------------#
    #                         HPC FOR VARSIM                       #
    #--------------------------------------------------------------#                

    def call_varsim(self, i):
        """Function to run the parallelisation.
        """
        # Select row in df
        df = self.df.iloc[i]
        # Command parameters
        args = f'--star_params {df.M} {df.R} {df.Teff} {df.logg} {df.MH}'
        if self.use_planet:
            args += f' --planet_params {self.t0} {self.Pp} {self.ep} {self.ip} {self.wp} {self.Rp} {self.Mp}'
            if self.use_moon:
                args += f' --moon_params {self.tau} {self.Pm} {self.em} {self.im} {self.wm} {self.Wm} {self.Rm} {self.Mm}'
        # Filename
        source_id = f'{i+1}'.zfill(9)
        args += f' -o {self.vdir}/varsource_{source_id}.txt'
        # Run simulation
        args = f'{self.VARSIM} {args} {self.kwargs}'
        os.system(args)

        
    def run_varsim(self, df, vdir=False, sim_range=False, use_planet=False, use_moon=False, kwargs=''):
        """Function to parallelize varsim.
        """
        # Make global parameters
        self.df = df
        self.use_planet = use_planet
        self.use_moon = use_moon
        self.kwargs = kwargs
        # Try to create folder
        if vdir: self.odir = vdir
        self.vdir.mkdir(parents=True, exist_ok=True)
        # Number of sims
        if sim_range:
            sim_range = range(sim_range[0]-1, sim_range[1])
        else:
            sim_range = range(df.shape[0])
        # Sanity check columns
        message = 'Check if columns are missing or mispelled..'
        cols = ['M', 'R', 'Teff', 'logg', 'MH']
        if not set(cols).issubset(df.columns):
            errorcode('error', f'Cannot find columns: {cols}. {message}')
        if use_planet:
            if not set(['t0', 'Pp', 'ep', 'ip', 'wp', 'Rp', 'Mp']).issubset(df.columns):
                errorcode('error', f'Cannot find columns: {cols}. {message}')
            if use_moon:
                cols = ['tau', 'Pm', 'em', 'im', 'wm', 'Wm', 'Rm', 'Mm']
                if not set(cols).issubset(df.columns):
                    errorcode('error', f'Cannot find columns: {cols}. {message}')
        # Setup and run simulations
        pqdm(sim_range, self.call_varsim, n_jobs=self.cpus)

    #--------------------------------------------------------------#
    #                      HPC FOR PLATONIUM                       #
    #--------------------------------------------------------------#                

    def get_job_data(self, df, groups=range(1,5), cameras=range(1,7), quarters=range(1,9)):
        """Create a job data file for platonium.
        Note that to request F-CAMs use: groups=range(5,7), cameras=(1,3)
        """
        ids = range(1, df.shape[0]+1)
        # Save file to project input folder
        ofile = self.pdir / 'input' / 'data_hpc.csv'
        getParamFile(ids, groups, cameras, quarters, ofile=ofile)
        # Read file and return df
        return pd.read_csv(ofile)


    def call_platonium(self, i):
        """Function to run the parallelisation.
        """
        # Select row in df
        df = self.df.iloc[i]
        # Command parameters
        args = f'{df.id} {df.group} {df.camera} {df.quarter}'        
        # Include varsource
        if self.varfile:
            source_id = f'{df.id}'.zfill(9)
            args += f' --varfile {self.vdir}/varsource_{source_id}.txt'
        # Run simulation
        os.system(f'{self.PLATONIUM} {args} {self.kwargs} --project {self.pdir}')

        
    def run_platonium(self, df, varfile=False, kwargs=''):
        """Function to parallelize varsim.
        """
        # Make global parameters
        self.df = df
        self.varfile = varfile
        self.kwargs = kwargs
        # Run simulations
        pqdm(range(df.shape[0]), self.call_platonium, n_jobs=self.cpus)
