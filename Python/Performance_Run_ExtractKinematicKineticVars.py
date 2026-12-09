# -*- coding: utf-8 -*-
"""
Created on Wed Sep 23 11:38:57 2020
Analyzing the force data from our Bertec duel belt Treadmill
Calculates relevent metrics for running and walking with optional parameters 
at the top. 
manualTrim = 1 means you want to plot each force time series 
and select when the trial starts and ends
plottingEnabled will show a plot for each iteration (not recommended)
fThresh is the force threshold to set force to 0
@author: Daniel.Feeney

Notes:
    Updated 10/2026 (E. Honert): COM work is also output per meter
    (COMWork_pos_dis, COMWork_neg_dis [J/m] = stride work / stride distance;
    stride distance = stride time x belt speed). On a treadmill at a set
    speed, a configuration that lengthens the stride does more work per
    stride but covers more distance, so J/m (cost of transport) is the
    preferred energy efficiency metric. Body mass (Mass) is output to
    compute J/kg/m.

    Left/right segmentation uses the best available signal: left knee
    flexion, LFootPosDetect, left toe height, then the M/L impulse (no motion
    capture). The M/L impulse agreed with the motion capture signals in only
    ~70% of the 2026 trials, but as every step is analyzed once (as the lead
    limb of its stride), a flipped side label does not change the work values.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import scipy
import scipy.signal as sig
from scipy.integrate import cumulative_trapezoid as cumtrapz
import tkinter as tk
from tkinter import messagebox
from TreadmillFunctions import (findLandings, findTakeoffs, calcVLR,
                                 trimForce, trimLandings, trimTakeoffs,
                                 findPosNegWork, askDataCheck, loadProcessingDecisions,
                                 saveProcessingDecision)

#______________________________________________________________________________
# Define constants and options
fThresh = 50 #below this value will be set to 0.
lookFwd = 50
timeToLoad = 150 #length to look forward for an impact peak
steady_time = 20 #time at the start of the trial to disregard while the athlete gets up to speed [sec]
avail_thresh = 0.5 #fraction of non-NaN samples required to use a motion capture signal for L/R
pd.options.mode.chained_assignment = None  # default='warn' set to warn for a lot of warnings

# Read in general treadmill data file
fPath = 'C:/Users/eric.honert/OneDrive - BOA Technology Inc/PFL Team - General/Testing Segments/Medical/2026_Performance_StokoII_Stoko/Treadmill/reexport/'
entries = [fName for fName in os.listdir(fPath) if fName.endswith('PerformanceTestData_V2.txt') and not fName.startswith('0_')]

# Names this script's decision file, 0_ProcessingDecisions_<scriptName>.csv.
# One data folder is often read by several scripts, and a trial that is no
# good for one analysis can be fine for another, so each keeps its own
# record rather than one script's rejection governing the rest.
scriptName = 'Run_KinematicKinetic'

# Data-quality decisions recorded by previous runs of this script. Loading
# these is what stops a trial being judged twice. Rejected files are left
# where they are so they can still be opened and looked at - it is this
# record, not the folder, that decides what gets processed.
decisions = loadProcessingDecisions(fPath, scriptName)

# Results from an out-of-date copy of this script will not match anyone
# else's. Asked only when nothing has been decided here yet: a decision file
# means the question was answered on an earlier run of this dataset.
if len(decisions) == 0:
    # Give this dialog its own window and put it in front. It is the first
    # thing the script does, so unlike the data check further down there is no
    # figure on screen to pull focus, and a borrowed default root can open the
    # box behind Spyder - which just looks like the script has hung.
    dialogRoot = tk.Tk()
    dialogRoot.withdraw()
    dialogRoot.attributes('-topmost', True)
    upToDate = messagebox.askyesno("Question", "Is this script up to date with main?",
                                   parent = dialogRoot)
    dialogRoot.destroy()
    # A plain error rather than SystemExit: these scripts get run a cell at a
    # time, and SystemExit can take the console with it. This stops just as
    # firmly, prints the reason, and leaves the console alone.
    if upToDate == False:
        raise RuntimeError('Pull this script from main before processing')

save_on = 0
# 0 = no data check, nothing is asked or recorded
# 1 = ask only about trials with no recorded decision (the normal setting)
# 2 = re-review EVERY trial, including ones previously rejected. Use after
#     changing processing, when earlier decisions may no longer hold. This
#     mode is good for reruning files with a different threshold or examining
#     files after a different filter has been applied.
data_check = 1

#______________________________________________________________________________
# list of functions

def intp_steps(var,fHS,fTO,GS):
    """
    Function to interpolate the variable of interest across a step
    (from foot contact to toe-off) in order to plot the
    variable of interest over top each other

    Parameters
    ----------
    var : list or numpy array
        Variable of interest. Can be taken from a dataframe or from a numpy array
    fHS : list
        Foot contact (heel strike) indices
    fTO : list
        Toe-off indices
    GS : list or numpy array
        Indices of good steps to interpolate

    Returns
    -------
    intp_var : numpy array
        Interpolated variable to 101 points with the number of columns dictated
        by the number of steps.

    """
    # Preallocate
    intp_var = np.zeros((101,len(GS)))
    # Index through the strides
    for jj, ii in enumerate(GS):
        dum = var[fHS[ii]:fTO[ii]+1]
        f = scipy.interpolate.interp1d(np.arange(0,len(dum)),dum)
        intp_var[:,jj] = f(np.linspace(0,len(dum)-1,101))
        
    return intp_var

def COMPower_Work_run(GRF,speed,slope,LHS,LTO,RHS,RTO,LGS,RGS,freq):
    """
    This function computes the center-of-mass power and work for the left and
    right limbs separately using the individual limbs method. The COM
    velocity is integrated over a stride (foot contact to the subsequent foot
    contact of the same foot) from the total GRF, and the mean COM velocity
    over the stride is set to the treadmill speed (consistent with the walking
    code). Both feet land sequentially on the same force plate, so the GRF of
    the lead limb is the plate GRF during its stance phase and zero after
    toe-off (swing phase).

    Parameters
    ----------
    GRF : numpy array (Nx3)
        Ground reaction force
    speed : float or int
        running speed
    slope : float or int
        slope of the treadmill (rad)
    LHS : numpy array (Nx1)
        Left heel strike (foot contact) array
    LTO : numpy array (Nx1)
        Left toe-off array
    RHS : numpy array (Nx1)
        Right heel strike (foot contact) array
    RTO : numpy array (Nx1)
        Right toe-off array
    LGS : numpy array (Nx1)
        Array of good strides for the left side
    RGS : numpy array (Nx1)
        Array of good strides for the right side
    freq : foat or int
        Data collection frequency

    Returns
    -------
    LCW_pos : list
        Left positive COM work [J]
    LCW_neg : list
        Left negative COM work [J]
    RCW_pos : list
        Right positive COM work [J]
    RCW_neg : list
        Right negative COM work [J]
    LCOM_power_store : numpy array
        Left time-continuous COM power curves
    RCOM_power_store : numpy array
        Right time-continuous COM power curves

    """
    # Compute the COM power using the individual limbs method

    # Debugging tool: Showing the time-continuous COM power
    show_COMpower = 0

    # First compute the approximate body weight: will need to rotate the
    # ground reaction forces into the inertial coordinate system
    BM = np.nanmean(GRF[:,1]*np.sin(slope)+GRF[:,2]*np.cos(slope))/9.81
    # Compute the COM acceleration
    acc = GRF/BM - [0,9.81*np.sin(slope),9.81*np.cos(slope)]

    # Pre-allocate variable space
    LCW_pos = []; LCW_neg = []
    RCW_pos = []; RCW_neg = []

    LCOM_power_store = np.zeros((101,len(LGS)))
    RCOM_power_store = np.zeros((101,len(RGS)))
    # Index through the good strides for computing Left COM Power + Work
    for cc,jj in enumerate(LGS):
        acc_stride = acc[LHS[jj]:LHS[jj+1],:]
        time_stride = np.array(range(len(acc_stride)))/freq
        com_vel = cumtrapz(acc_stride,time_stride,initial=0,axis=0)
        com_vel = com_vel - np.mean(com_vel,axis=0) + [0,speed,0]
        # Lead limb GRF: zero after toe-off, when the opposite foot is on the plate
        GRF_lead = np.array(GRF[LHS[jj]:LHS[jj+1],:])
        GRF_lead[LTO[jj]-LHS[jj]:,:] = 0
        # COM Power
        com_power = np.sum(com_vel*GRF_lead,axis=1)
        # Compute the positive/negative work
        # Note: this may need to be updated for level ground for collision/push-off work
        [pos_tmp,neg_temp] = findPosNegWork(com_power,freq)

        LCW_pos.append(pos_tmp)
        LCW_neg.append(neg_temp)
        # Store the time-continous COM curve
        f = scipy.interpolate.interp1d(np.arange(0,len(com_power)),com_power)
        LCOM_power_store[:,cc] = f(np.linspace(0,len(com_power)-1,101))

    # Index through the good strides for computing Right COM Power + Work
    for cc,jj in enumerate(RGS):
        acc_stride = acc[RHS[jj]:RHS[jj+1],:]
        time_stride = np.array(range(len(acc_stride)))/freq
        com_vel = cumtrapz(acc_stride,time_stride,initial=0,axis=0)
        com_vel = com_vel - np.mean(com_vel,axis=0) + [0,speed,0]
        # Lead limb GRF: zero after toe-off, when the opposite foot is on the plate
        GRF_lead = np.array(GRF[RHS[jj]:RHS[jj+1],:])
        GRF_lead[RTO[jj]-RHS[jj]:,:] = 0
        # COM Power
        com_power = np.sum(com_vel*GRF_lead,axis=1)
        # Compute the positive/negative work
        [pos_tmp,neg_temp] = findPosNegWork(com_power,freq)

        RCW_pos.append(pos_tmp)
        RCW_neg.append(neg_temp)
        # Store the time-continous COM curve
        f = scipy.interpolate.interp1d(np.arange(0,len(com_power)),com_power)
        RCOM_power_store[:,cc] = f(np.linspace(0,len(com_power)-1,101))

    # Debugging tool: examine the time-continous curves
    if show_COMpower == 1:
        plt.plot(LCOM_power_store,'k')
        plt.plot(RCOM_power_store,'r')
        plt.close() # create a breakpoint here for visualizing plots

    return(LCW_pos,LCW_neg,RCW_pos,RCW_neg,LCOM_power_store,RCOM_power_store)

def neighbour_diff(var):
    """
    Compare each step's value to the average of its neighbouring steps. This
    removes slow drift and offsets in the signal so that the alternating
    left/right pattern remains.

    Parameters
    ----------
    var : numpy array
        Value of the signal for each step (e.g. at mid-stance)

    Returns
    -------
    var_nb : numpy array
        Step value minus the mean of the neighbouring steps

    """
    # Preallocate
    var_nb = np.zeros(len(var))
    for jj in range(1,len(var)-1):
        var_nb[jj] = var[jj] - (var[jj-1] + var[jj+1])/2
    var_nb[0] = var[0] - var[1]; var_nb[-1] = var[-1] - var[-2]

    return(var_nb)

def LR_vote(right_step, valid, even_step):
    """
    Majority vote of whether the even steps are right steps.

    Parameters
    ----------
    right_step : numpy array (bool)
        True when the signal indicates that the step is a right step
    valid : numpy array (bool)
        Steps to include in the vote (good steps with a finite signal)
    even_step : numpy array (bool)
        True for the even numbered steps

    Returns
    -------
    vote : float
        Fraction of the valid steps where an even step = right step. NaN if
        there are no valid steps.

    """
    agree = right_step == even_step
    agree = agree[valid]
    if len(agree) == 0:
        vote = np.nan
    else:
        vote = np.mean(agree)

    return(vote)


#Preallocation

# Study Details:
oSub = []
oConfig = []
oSlope = []
oSesh = []
oSpeed = []
oMass = []
Side = []
oLRmethod = []

# Force Plate Variables
CTs = []
StrideTime = []
StrideDist = []
VALRs = []
PkMed = []
PkLat = []
peakBrakeF = []
brakeImpulse = []
propImpulse = []
COMWork_pos = []
COMWork_neg = []

# Kinematic/Kinetic Variables
pAnkEvVel = []
AnkWork_pos = []
AnkWork_neg = []



## loop through the selected files
   
for ii, entry in enumerate(entries):
    # try:
        # A trial rejected in a previous run is skipped. The file is still
        # there to open and look at: the recorded decision governs, not the
        # folder
        priorDecision = decisions.get(entry, '')
        if priorDecision == 'bad' and data_check != 2:
            print('Previously excluded, skipping: ' + entry)
            continue

        # Clear the previous trial's cyclic detections. They are assigned
        # inside conditionals, so a trial that skips a detection would keep
        # the last trial's events and be processed against them silently.
        landings = []
        takeoffs = []
        trimmedLandings = []
        trimmedTakeoffs = []
        LHS = []; LTO = []; LGS = []
        RHS = []; RTO = []; RGS = []

        fName = entry #Load one file at a time
        print(fName)
        
        #Parse file name into subject and configuration: temp names 
        tmpSub = fName.split(sep = "_")[0]
        tmpConfig = fName.split(sep = "_")[1]
        tmpOrd = fName.split(sep = "_")[3].split(sep = ' ')[0]
        
        # Dictate the slope and the direction of walking
        if fName.count('DH'):
            speed = -1.2
            tmpCond = 'Downhill'
            tmpSlope = -10
            # Set the angle of the treadmill
            ang = 10*np.pi/180
            
            
        elif fName.count('UH'):
            speed = 1.2
            tmpCond = 'Uphill'
            tmpSlope = 10
            # Set the angle of the treadmill
            ang = 10*np.pi/180
            
        elif fName.count('run'): 
            speed = 3.0
            tmpCond = 'Level'
            tmpSlope = 0
            ang = 0
        else:
            print('Defaulting to 0 Slope and Running Speed of 3.0 m/s')
            speed = 3.0
            tmpCond = 'Level'
            tmpSlope = 0
            ang = 0
            

        # Extract data frequency
        freq = pd.read_csv(fPath+fName,sep='\t',usecols=[0], nrows=1, skiprows=[0,1], header = 0)
        freq = freq.values.tolist()
        freq = freq[0][0]
        
        # Open the treadmill data
        dat = pd.read_csv(fPath+fName,sep='\t', skiprows = 8, header = 0)

        # Always check force directions
        if np.mean(dat.Left_GRF_Z) < 0:
            dat.Left_GRF_X = -1 * dat.Left_GRF_X
            dat.Left_GRF_Y = 1 * dat.Left_GRF_Y
            dat.Left_GRF_Z = -1 * dat.Left_GRF_Z
            
        else:
            dat.Left_GRF_Y = -1 * dat.Left_GRF_Y
        
        LGRF = np.array(list(zip(dat.Left_GRF_X,dat.Left_GRF_Y,dat.Left_GRF_Z)))

        # Extract subject mass from forces: during steady running the average
        # vertical GRF equals body weight (plus the shoe mass). Only use the
        # steady state portion of the trial.
        # Note: average Mass across a subject's trials before normalizing (J/kg/m)
        # so that the shoe mass does not introduce a configuration effect
        steady_GRFz = LGRF[int(steady_time*freq):,2]
        mass = np.nanmean(steady_GRFz)/9.81
        
        # Trim the trials to a smaller section and threshold force
        forceDat = dat
        
        MForce = dat.Left_GRF_X
        if tmpCond == 'Downhill':
            brakeFilt = -np.array(dat.Left_GRF_Y) 
        else:
            brakeFilt = np.array(dat.Left_GRF_Y) 
            
        forceZ = trimForce(dat.Left_GRF_Z, fThresh)        
                
        #find the landings and takeoffs of the FP as vectors
        landings = findLandings(forceZ, fThresh)
        takeoffs = findTakeoffs(forceZ, fThresh)

        trimmedTakeoffs = trimTakeoffs(landings, takeoffs)
        if landings[-1] > trimmedTakeoffs[-1]:
            trimmedLandings = landings[0:-1]
        else:
            trimmedLandings = landings
        trimmedLandings = np.array(trimmedLandings)
        trimmedTakeoffs = np.array(trimmedTakeoffs)

        ## check to make sure brake force is applied in the correct direction ##
        if np.mean(brakeFilt[landings[1]:landings[1]+100]) > 0:
            brakeFilt = -1 * brakeFilt

        # Need to eliminate bad strides
        # Assume: that most of the strides are good
        step_time = []
        for jj, val in enumerate(trimmedLandings):
            step_time.append(trimmedTakeoffs[jj] - val)

        # Crossover detection: Create a variable for "Good Steps"
        # Note: the last statement is to ensure that steady state running is
        # attained: the athlete is often getting up to speed during the first
        # 20 seconds of the trial, so those steps are disregarded.
        # Note: some trials are exported without the right force plate (all
        # NaN). The crossover check cannot be performed for these trials, so
        # rely on the stride checks below (a crossover onto the right belt
        # shows up as a missing contact on the left force plate).
        RFP_avail = dat.Right_GRF_Z.isna().all() == False
        if RFP_avail == False:
            print('Right force plate data not available: crossover check not performed')

        good_step = np.zeros(len(trimmedLandings),dtype=bool)
        for jj, val in enumerate(trimmedLandings):
            if RFP_avail:
                no_crossover = np.min(dat.Right_GRF_Z[val:trimmedTakeoffs[jj]]) < fThresh
            else:
                no_crossover = True
            if step_time[jj] < np.median(step_time) + 20 and no_crossover and val > steady_time*freq:
                good_step[jj] = True

        #______________________________________________________________
        # Left/Right Step Segmentation
        # Both feet step sequentially on the same force plate. Sum the M/L GRF
        # (X) over each stance phase: with Z vertical (up) and Y forward (A/P),
        # X points laterally to the right, so the right foot, which pushes
        # medially, has a negative M/L impulse. Right = negative.
        ML_imp = np.zeros(len(trimmedLandings))
        for jj, val in enumerate(trimmedLandings):
            ML_imp[jj] = np.sum(LGRF[val:trimmedTakeoffs[jj],0])/freq

        # The sign of a single step's M/L impulse is not reliable for runners
        # with a narrow step width, and an M/L force offset biases every step
        # towards one side. Compare each step to the average of its
        # neighbouring steps to remove the offset/drift.
        ML_nb = neighbour_diff(ML_imp)

        # Note: for downhill (backwards walking) the participant faces the
        # opposite direction on the treadmill, so the M/L sign flips with
        # respect to the body and the left/right labels are switched
        if tmpCond == 'Downhill':
            ML_nb_body = -ML_nb
        else:
            ML_nb_body = ML_nb

        # Running on a single force plate: foot contacts strictly alternate
        # (checked on the 2025 Kailas data: no missed contacts in 40 trials).
        # Assign sides by alternation and use a majority vote of the good
        # steps to decide whether the even steps are right or left. Each
        # signal is sampled at mid-stance and compared to the neighbouring
        # steps to remove offsets/drift.
        mid_stance = (trimmedLandings + trimmedTakeoffs)//2
        even_step = np.arange(len(trimmedLandings)) % 2 == 0

        ML_valid = good_step & np.isfinite(ML_nb_body)
        vote_ML = LR_vote(ML_nb_body < 0, ML_valid, even_step)

        # 1: Left knee sagittal angle. Flexion is negative in this export, so
        # the left knee is less flexed (higher) in left stance than in
        # mid-swing (right stance). Right = lower than neighbours. Note: this
        # gave a 95-100% vote margin on the StokoII trials with knee data.
        vote_knee = np.nan
        if 'LKneeAngle_Sagittal' in dat.columns:
            LKneeSag = np.array(dat.LKneeAngle_Sagittal)
            if np.mean(np.isfinite(LKneeSag)) > avail_thresh:
                KS_nb = neighbour_diff(LKneeSag[mid_stance])
                KS_valid = good_step & np.isfinite(KS_nb)
                vote_knee = LR_vote(KS_nb < 0, KS_valid, even_step)

        # 2: Left foot position: the left foot is on the plate when
        # LFootPosDetect is at a local maximum (agreed with the knee flexion
        # on all 59 StokoII trials with both). Right = lower than neighbours.
        vote_foot = np.nan
        if 'LFootPosDetect' in dat.columns:
            LFootPos = np.array(dat.LFootPosDetect)
            if np.mean(np.isfinite(LFootPos)) > avail_thresh:
                FP_nb = neighbour_diff(LFootPos[mid_stance])
                FP_valid = good_step & np.isfinite(FP_nb)
                vote_foot = LR_vote(FP_nb < 0, FP_valid, even_step)

        # 3: Left toe vertical position (e.g. Speedland export): the left toe
        # is on the belt (low) during left stance and in swing (high) during
        # right stance. Right = higher than neighbours.
        vote_toe = np.nan
        if 'LeftToeZPosition' in dat.columns:
            LToeZ = np.array(dat.LeftToeZPosition)
            if np.mean(np.isfinite(LToeZ)) > avail_thresh:
                TZ_nb = neighbour_diff(LToeZ[mid_stance])
                TZ_valid = good_step & np.isfinite(TZ_nb)
                vote_toe = LR_vote(TZ_nb > 0, TZ_valid, even_step)

        # Use the best available signal: 4: the M/L impulse if there is no
        # motion capture
        if np.isfinite(vote_knee):
            LR_method = 'KneeFlex'
            vote_margin = vote_knee
            LR_nb = KS_nb
        elif np.isfinite(vote_foot):
            LR_method = 'FootPos'
            vote_margin = vote_foot
            LR_nb = FP_nb
        elif np.isfinite(vote_toe):
            LR_method = 'ToeZ'
            vote_margin = vote_toe
            LR_nb = -TZ_nb
        else:
            LR_method = 'ML'
            vote_margin = vote_ML
            LR_nb = ML_nb_body

        step_side = []
        for jj in range(len(trimmedLandings)):
            if even_step[jj] == (vote_margin > 0.5):
                step_side.append('Right')
            else:
                step_side.append('Left')
        step_side = np.array(step_side)
        # A vote margin close to 50% means that the side assignment is uncertain
        print('L/R method: ' + LR_method + ', vote margin: ' + str(round(max(vote_margin,1-vote_margin)*100,1)) + '%')

        L_idx = np.where(step_side == 'Left')[0]
        R_idx = np.where(step_side == 'Right')[0]
        LHS = trimmedLandings[L_idx]; RHS = trimmedLandings[R_idx]
        LTO = trimmedTakeoffs[L_idx]; RTO = trimmedTakeoffs[R_idx]
        L_good_step = good_step[L_idx]; R_good_step = good_step[R_idx]

        # GS: good strides - the step must be a good step, the stride
        # (foot contact to subsequent foot contact of the same foot) must have
        # exactly 1 opposite foot contact within it (checks that the left/right
        # segmentation alternates and no contacts were missed), and the stride
        # time must be physiologically reasonable
        timemin = 0.3
        timemax = 2
        LGS = []
        for jj in range(len(LHS)-1):
            n_opp = np.sum((RHS > LHS[jj]) & (RHS < LHS[jj+1]))
            if L_good_step[jj] and n_opp == 1 and LHS[jj+1] - LHS[jj] > timemin*freq and LHS[jj+1] - LHS[jj] < timemax*freq:
                LGS.append(jj)
        LGS = np.array(LGS)

        RGS = []
        for jj in range(len(RHS)-1):
            n_opp = np.sum((LHS > RHS[jj]) & (LHS < RHS[jj+1]))
            if R_good_step[jj] and n_opp == 1 and RHS[jj+1] - RHS[jj] > timemin*freq and RHS[jj+1] - RHS[jj] < timemax*freq:
                RGS.append(jj)
        RGS = np.array(RGS)

        # Compute COM work
        [LCW_pos,LCW_neg,RCW_pos,RCW_neg,LCOMdebug,RCOMdebug] = COMPower_Work_run(LGRF,speed,ang,LHS,LTO,RHS,RTO,LGS,RGS,freq)

        #______________________________________________________________
        # Debugging: Creation of dialog box for looking where foot contact are accurate
        answer = True # if data check is off.
        # Debugging plots: Left = black, Right = red
        if priorDecision == 'good' and data_check == 1:
            print('Previously accepted, not asking again: ' + fName)
        elif data_check >= 1:
            plt.figure(figsize=(16,5))
            plt.subplot(1,4,1)
            plt.plot(intp_steps(LGRF[:,1],LHS,LTO,LGS),'k')
            plt.plot(intp_steps(LGRF[:,1],RHS,RTO,RGS),'r')
            plt.ylabel('A/P GRF [N]')
            plt.xlabel('% Step')

            plt.subplot(1,4,2)
            plt.plot(intp_steps(LGRF[:,2],LHS,LTO,LGS),'k')
            plt.plot(intp_steps(LGRF[:,2],RHS,RTO,RGS),'r')
            plt.ylabel('Vertical GRF [N]')
            plt.xlabel('% Step')

            plt.subplot(1,4,3)
            plt.plot(LCOMdebug,'k')
            plt.plot(RCOMdebug,'r')
            plt.ylabel('COM Power [W]')
            plt.xlabel('% Stride')

            # Check the left/right segmentation with the signal used for the
            # vote: most left steps should sit above zero and most right
            # steps below zero
            plt.subplot(1,4,4)
            plt.plot(L_idx,LR_nb[L_idx],'ko')
            plt.plot(R_idx,LR_nb[R_idx],'ro')
            plt.axhline(0,color='gray')
            plt.ylabel(LR_method + ' - Neighbours')
            plt.xlabel('Step #')
            plt.tight_layout()

            answer = askDataCheck()

            if answer == False:
                print('Adding file to bad file list')
                plt.close()
            else:
                # The figure is saved here, beside the code that drew it. The
                # block below is also reached with the data check off and on a
                # trial accepted in an earlier run, where no figure is open and
                # savefig would write out a blank one.
                saveFolder = fPath + 'TreadmillPlots'
                if os.path.exists(saveFolder) == False:
                  os.mkdir(saveFolder)
                plt.savefig(saveFolder + '/' + fName.split('.csv')[0] +'.png')
                plt.close()

        # Record the decision straight away, inside the loop, so a run that
        # fails later keeps every decision made so far
        if answer is not None and (priorDecision == '' or data_check == 2):
            if answer == False:
                saveProcessingDecision(fPath, scriptName, entry, 'bad',
                                       Subject=tmpSub, Config=tmpConfig,
                                       reason='rejected at the data check')
            else:
                saveProcessingDecision(fPath, scriptName, entry, 'good',
                                       Subject=tmpSub, Config=tmpConfig)

            # Index through the left good strides
            for cc, jj in enumerate(LGS):
                    try:
                        # Compute force-based metrics
                        # Loading Rate: used for fit purposes, not injury. Great Easter Egg, Eric
                        VALRs.append(calcVLR(forceZ, LHS[jj]+1, 150, timeToLoad, freq))
                        # Contact Time
                        CTs.append((LTO[jj] - LHS[jj])/freq)
                        # Stride time and distance: foot contact to the
                        # subsequent foot contact of the same foot
                        StrideTime.append((LHS[jj+1] - LHS[jj])/freq)
                        StrideDist.append((LHS[jj+1] - LHS[jj])/freq*abs(speed))
                        # Peak Medial/Lateral forces
                        PkMed.append(np.max(MForce[LHS[jj]:LTO[jj]]))
                        PkLat.append(np.min(MForce[LHS[jj]:LTO[jj]]))
                        # Braking and Propulsive Force Metrics
                        brakeImpulse.append(sum(i for i in brakeFilt[LHS[jj]:LTO[jj]] if i < 0)/freq) #sum all negative brake force vals
                        propImpulse.append(sum(i for i in brakeFilt[LHS[jj]:LTO[jj]] if i > 0)/freq) #sum all positive values
                        peakBrakeF.append(np.min(brakeFilt[LHS[jj]:LTO[jj]]))
                        COMWork_pos.append(LCW_pos[cc])
                        COMWork_neg.append(LCW_neg[cc])

                        # MoCap+ metrics
                        pAnkEvVel.append(np.nan)
                        AnkWork_pos.append(np.nan)
                        AnkWork_neg.append(np.nan)

                        # Append study details
                        oSub.append(tmpSub)
                        oConfig.append(tmpConfig)
                        oSlope.append(tmpSlope)
                        oSesh.append(tmpOrd)
                        oSpeed.append(abs(speed))
                        oMass.append(mass)
                        Side.append('Left')
                        oLRmethod.append(LR_method)
                    except:
                        print(LHS[jj])

            # Index through the right good strides
            for cc, jj in enumerate(RGS):
                    try:
                        # Compute force-based metrics
                        VALRs.append(calcVLR(forceZ, RHS[jj]+1, 150, timeToLoad, freq))
                        CTs.append((RTO[jj] - RHS[jj])/freq)
                        StrideTime.append((RHS[jj+1] - RHS[jj])/freq)
                        StrideDist.append((RHS[jj+1] - RHS[jj])/freq*abs(speed))
                        PkMed.append(np.max(MForce[RHS[jj]:RTO[jj]]))
                        PkLat.append(np.min(MForce[RHS[jj]:RTO[jj]]))
                        brakeImpulse.append(sum(i for i in brakeFilt[RHS[jj]:RTO[jj]] if i < 0)/freq)
                        propImpulse.append(sum(i for i in brakeFilt[RHS[jj]:RTO[jj]] if i > 0)/freq)
                        peakBrakeF.append(np.min(brakeFilt[RHS[jj]:RTO[jj]]))
                        COMWork_pos.append(RCW_pos[cc])
                        COMWork_neg.append(RCW_neg[cc])

                        # MoCap+ metrics
                        pAnkEvVel.append(np.nan)
                        AnkWork_pos.append(np.nan)
                        AnkWork_neg.append(np.nan)

                        # Append study details
                        oSub.append(tmpSub)
                        oConfig.append(tmpConfig)
                        oSlope.append(tmpSlope)
                        oSesh.append(tmpOrd)
                        oSpeed.append(abs(speed))
                        oMass.append(mass)
                        Side.append('Right')
                        oLRmethod.append(LR_method)
                    except:
                        print(RHS[jj])

outcomes = pd.DataFrame({'Subject':list(oSub), 'Config': list(oConfig),'Slope': list(oSlope),'Speed': list(oSpeed), 'Order': list(oSesh),
                         'Mass': list(oMass), 'Side': list(Side), 'LR_method': list(oLRmethod), 'CT':list(CTs), 'StrideTime': list(StrideTime), 'StrideDist': list(StrideDist), 'VALR': list(VALRs), 'pMF':list(PkMed), 'pLF':list(PkLat),
                         'pBF': list(peakBrakeF), 'brakeImpulse': list(brakeImpulse), 'PropImp':list(propImpulse),
                         'pAnkEvVel': list(pAnkEvVel), 'COMWork_pos': list(COMWork_pos), 'COMWork_neg': list(COMWork_neg),
                         'AnkWork_pos': list(AnkWork_pos), 'AnkWork_neg': list(AnkWork_neg)})

# COM work per meter (cost of transport): stride work / stride distance [J/m]
outcomes['COMWork_pos_dis'] = outcomes['COMWork_pos']/outcomes['StrideDist']
outcomes['COMWork_neg_dis'] = outcomes['COMWork_neg']/outcomes['StrideDist']


outfileName = fPath + '0_TreadmillOutcomes_v3.csv'
if save_on == 1 and data_check < 2:
    # Written fresh each run, never appended. Appending duplicates every row
    # when a study is re-processed after more data is collected, and a trial
    # rejected on a later pass would keep its old row alongside the rejection.
    outcomes.to_csv(outfileName, header=True, index = False)




