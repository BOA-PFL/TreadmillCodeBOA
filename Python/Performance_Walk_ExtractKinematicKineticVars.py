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
"""

import pandas as pd
import numpy as np
from numpy import cos,sin
import matplotlib.pyplot as plt
import os
import scipy
import scipy.signal as sig
from scipy.integrate import cumulative_trapezoid
import tkinter as tk
from tkinter import messagebox
from TreadmillFunctions import (findLandings, findTakeoffs, calcVLR,
                                 calcPeakBrake, findNextZero, delimitTrial,
                                 filterForce, trimForce, trimLandings,
                                 trimTakeoffs, forceMatrix, findPosNegWork,
                                 askDataCheck, loadProcessingDecisions, saveProcessingDecision)


fPath = 'Z:\\Testing Segments\\WorkWear\\2025\\2025_WWDrape_Materials_Danner\\Treadmill\\'
entries = [fName for fName in os.listdir(fPath) if fName.endswith('PerformanceTestData_V2.txt') and not fName.startswith('0_')]

# Names this script's decision file, 0_ProcessingDecisions_<scriptName>.csv.
# One data folder is often read by several scripts, and a trial that is no
# good for one analysis can be fine for another, so each keeps its own
# record rather than one script's rejection governing the rest.
scriptName = 'Walk_KinematicKinetic'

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

# Define constants and options
fThresh = 50 #below this value will be set to 0.
lookFwd = 50
timeToLoad = 150 #length to look forward for an impact peak
steady_time = 20 #time at the start of the trial to disregard while the athlete gets up to speed [sec]
save_on = 0
# 0 = no data check, nothing is asked or recorded
# 1 = ask only about trials with no recorded decision (the normal setting)
# 2 = re-review EVERY trial, including ones previously rejected. Use after
#     changing processing, when earlier decisions may no longer hold. This
#     mode is good for reruning files with a different threshold or examining
#     files after a different filter has been applied.
data_check = 1
pd.options.mode.chained_assignment = None  # default='warn' set to warn for a lot of warnings


### set plot font size ###
SMALL_SIZE = 14
MEDIUM_SIZE = 16
BIGGER_SIZE = 18

plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
#______________________________________________________________________________
# list of functions

def intp_strides(var,landings,GS):
    """
    Function to interpolate the variable of interest across a stride
    (from foot contact to subsiquent foot contact) in order to plot the
    variable of interest over top each other

    Parameters
    ----------
    var : list or numpy array
        Variable of interest. Can be taken from a dataframe or from a numpy array
    landings : list
        Foot contact indicies
    GS : list or numpy array
        Indices of good strides to interpolate

    Returns
    -------
    intp_var : numpy array
        Interpolated variable to 101 points with the number of columns dictated
        by the number of strides.

    """
    # Preallocate
    intp_var = np.zeros((101,len(GS)-1))
    # Index through the strides
    for ii in range(len(GS)-1):
        dum = var[landings[GS[ii]]:landings[GS[ii]+1]]
        f = scipy.interpolate.interp1d(np.arange(0,len(dum)),dum)
        intp_var[:,ii] = f(np.linspace(0,len(dum)-1,101))
        
    return intp_var

def COMPower_Work_walking(LeftGRF,RightGRF,slope,walk_speed,LeftHS,RightHS,LeftGS,RightGS,freq):
    """
    This function computes the center-of-mass power and work for both
    limbs separately

    Parameters
    ----------
    LeftGRF : numpy array (Nx3)
        Left foot GRF
    RightGRF : numpy array (Nx3)
        Right foot GRF
    slope : float or int
        slope of the treadmill
    walk_speed : float or int
        velocity of the treadmill
    LeftHS : numpy array (Nx1)
        Left heel strike (foot contact) array
    RightHS : numpy array (Nx1)
        Right heel strike (foot contact) array
    LeftGS : numpy array (Nx1)
        Array of good strides for the left side
    RightGS : numpy array (Nx1)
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
    mass : float
        Estimated body mass [kg]

    """
    # Compute the COM power using the individual limbs method

    # First compute the approximate body weight: will need to rotate the
    # ground reaction forces into the inertial coordinate system
    mass = np.nanmean(LeftGRF[:,1]*np.sin(slope)+LeftGRF[:,2]*np.cos(slope)+RightGRF[:,1]*np.sin(slope)+RightGRF[:,2]*np.cos(slope))/9.81
    # Compute the COM acceleration
    acc = (LeftGRF+RightGRF)/mass - [0,9.81*np.sin(slope),9.81*np.cos(slope)]

    # Pre-allocate variable space
    LCW_pos = []; LCW_neg = []
    RCW_pos = []; RCW_neg = []

    LCOM_power_store = np.zeros((101,len(LeftGS)))
    RCOM_power_store = np.zeros((101,len(RightGS)))
    # Index through the good strides for computing Left COM Power + Work
    for cc, jj in enumerate(LeftGS):
        acc_stride = acc[LeftHS[jj]:LeftHS[jj+1],:]
        time_stride = np.array(range(len(acc_stride)))/freq
        com_vel = cumulative_trapezoid(acc_stride,time_stride,initial=0,axis=0)
        com_vel = com_vel - np.mean(com_vel,axis=0) + [0,walk_speed,0]
        # COM Power
        com_power_lead = np.sum(com_vel*LeftGRF[LeftHS[jj]:LeftHS[jj+1],:],axis=1)
        # Compute the positive/negative work
        [pos_tmp,neg_temp] = findPosNegWork(com_power_lead,freq)

        LCW_pos.append(pos_tmp)
        LCW_neg.append(neg_temp)
        # Store the time-continous COM curve
        f = scipy.interpolate.interp1d(np.arange(0,len(com_power_lead)),com_power_lead)
        LCOM_power_store[:,cc] = f(np.linspace(0,len(com_power_lead)-1,101))

    # Index through the good strides for computing Right COM Power + Work
    for cc, jj in enumerate(RightGS):
        acc_stride = acc[RightHS[jj]:RightHS[jj+1],:]
        time_stride = np.array(range(len(acc_stride)))/freq
        com_vel = cumulative_trapezoid(acc_stride,time_stride,initial=0,axis=0)
        com_vel = com_vel - np.mean(com_vel,axis=0) + [0,walk_speed,0]
        # COM Power
        com_power_lead = np.sum(com_vel*RightGRF[RightHS[jj]:RightHS[jj+1],:],axis=1)
        # Compute the positive/negative work
        [pos_tmp,neg_temp] = findPosNegWork(com_power_lead,freq)

        RCW_pos.append(pos_tmp)
        RCW_neg.append(neg_temp)
        # Store the time-continous COM curve
        f = scipy.interpolate.interp1d(np.arange(0,len(com_power_lead)),com_power_lead)
        RCOM_power_store[:,cc] = f(np.linspace(0,len(com_power_lead)-1,101))

    return(LCW_pos,LCW_neg,RCW_pos,RCW_neg,LCOM_power_store,RCOM_power_store,mass)

def makeVizPlotForce(LGRF, RGRF, LHS, RHS, LGS, RGS, downhill):
    """
    Create a 2x3 panel plot of GRF components for both legs.
    Top row: left force plate, bottom row: right force plate.
    Note: for downhill (backwards walking), the left force plate corresponds
    to the right leg and vice versa, so labels are swapped accordingly.

    Parameters
    ----------
    LGRF : numpy array (Nx3)
        Left force plate ground reaction force [X, Y, Z]
    RGRF : numpy array (Nx3)
        Right force plate ground reaction force [X, Y, Z]
    LHS : numpy array
        Left side heel strike (foot contact) indices
    RHS : numpy array
        Right side heel strike (foot contact) indices
    LGS : numpy array
        Left side good stride indices
    RGS : numpy array
        Right side good stride indices
    downhill : bool
        True if the condition is downhill (backwards walking), which swaps
        the leg labels on the plot

    Returns
    -------
    None
        Displays a matplotlib figure

    """
    if downhill:
        topLabel = 'Right Leg'
        botLabel = 'Left Leg'
    else:
        topLabel = 'Left Leg'
        botLabel = 'Right Leg'

    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    # Top row: Left force plate GRFs
    axes[0,0].plot(intp_strides(LGRF[:,0], LHS, LGS),'k')
    axes[0,0].set_ylabel(topLabel + ' GRF X (N)')
    axes[0,1].plot(intp_strides(LGRF[:,1], LHS, LGS),'k')
    axes[0,1].set_ylabel(topLabel + ' GRF Y (N)')
    axes[0,2].plot(intp_strides(LGRF[:,2], LHS, LGS),'k')
    axes[0,2].set_ylabel(topLabel + ' GRF Z (N)')
    # Bottom row: Right force plate GRFs
    axes[1,0].plot(intp_strides(RGRF[:,0], RHS, RGS),'k')
    axes[1,0].set_ylabel(botLabel + ' GRF X (N)')
    axes[1,1].plot(intp_strides(RGRF[:,1], RHS, RGS),'k')
    axes[1,1].set_ylabel(botLabel + ' GRF Y (N)')
    axes[1,2].plot(intp_strides(RGRF[:,2], RHS, RGS),'k')
    axes[1,2].set_ylabel(botLabel + ' GRF Z (N)')
    plt.tight_layout()
    
#______________________________________________________________________________
#Preallocation

# Study Details:
oSub = []
oConfig = []
oSlope = []
oSesh = []
oSpeed = []
oMass = []
Side = []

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
for ii in range(len(entries)):
    # try:
        # A trial rejected in a previous run is skipped. The file is still
        # there to open and look at: the recorded decision governs, not the
        # folder
        priorDecision = decisions.get(entries[ii], '')
        if priorDecision == 'bad' and data_check != 2:
            print('Previously excluded, skipping: ' + entries[ii])
            continue

        # Clear the previous trial's cyclic detections. They are assigned
        # inside conditionals, so a trial that skips a detection would keep
        # the last trial's events and be processed against them silently.
        LHS = []; LTO = []; LGS = []
        RHS = []; RTO = []; RGS = []

        fName = entries[ii] #Load one file at a time
        print(fName)
        
        #Parse file name into subject and configuration: temp names 
        tmpSub = fName.split(sep = "_")[0]
        tmpConfig = fName.split(sep = "_")[1]
        tmpOrder = fName.split(sep = "_")[3][0]
        
        # Dictate the slope and the direction of walking
        if fName.count('DH'):
            speed = -1.2
            tmpCond = 'Downhill'
            tmpSlope = -10
            # Set the angle of the treadmill
            ang = 10*np.pi/180
            
            
        else:
            speed = 1.2
            tmpCond = 'Uphill'
            tmpSlope = 10
            # Set the angle of the treadmill
            ang = 10*np.pi/180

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
            dat.Right_GRF_X = -1 * dat.Right_GRF_X
            dat.Right_GRF_Y = 1 * dat.Right_GRF_Y
            dat.Right_GRF_Z = -1 * dat.Right_GRF_Z
        else:
            dat.Left_GRF_Y = -1 * dat.Left_GRF_Y
            dat.Right_GRF_Y = -1 * dat.Right_GRF_Y
            
        LGRF = np.array(list(zip(dat.Left_GRF_X,dat.Left_GRF_Y,dat.Left_GRF_Z)))
        RGRF = np.array(list(zip(dat.Right_GRF_X,dat.Right_GRF_Y,dat.Right_GRF_Z)))
        # Trim the trials to a smaller section and threshold force
        forceDat = dat

        # Threshold both left and right GRFs
        idx = LGRF[:,2] < fThresh
        LGRF[idx,:] = 0
        idx = RGRF[:,2] < fThresh
        RGRF[idx,:] = 0

        # Find the landings and takeoffs for each side
        # Note: if the trial ends mid-step, the last landing has no take-off
        # and is removed so that the landings and take-offs are paired
        LHS = np.array(findLandings(LGRF[:,2], fThresh))
        LTO = findTakeoffs(LGRF[:,2], fThresh)
        LTO = np.array(trimTakeoffs(LHS, LTO))
        if LHS[-1] > LTO[-1]:
            LHS = LHS[0:-1]

        RHS = np.array(findLandings(RGRF[:,2], fThresh))
        RTO = findTakeoffs(RGRF[:,2], fThresh)
        RTO = np.array(trimTakeoffs(RHS, RTO))
        if RHS[-1] > RTO[-1]:
            RHS = RHS[0:-1]

        # Medial force for each side
        LMForce = LGRF[:,0]
        RMForce = RGRF[:,0]
        # Brake force for each side (sign depends on walking direction)
        if tmpCond == 'Downhill':
            LBrakeFilt = -LGRF[:,1]
            RBrakeFilt = -RGRF[:,1]
        else:
            LBrakeFilt = LGRF[:,1]
            RBrakeFilt = RGRF[:,1]

        timemin = 0.3
        timemax = 2

        # GS: good strides - make sure that there are no cross over steps & that
        # the athlete has reached steady state: the athlete is often getting
        # up to speed during the first 20 seconds of the trial. The stride
        # must also contain exactly 1 opposite foot contact (no missed contacts),
        # as the stride distance is used to compute COM work per meter.
        LGS = []
        for jj in range(len(LHS)-1):
            n_opp = np.sum((RHS > LHS[jj]) & (RHS < LHS[jj+1]))
            if LHS[jj] > steady_time*freq and LHS[jj+1] - LHS[jj] > timemin*freq and LHS[jj+1] - LHS[jj] < timemax*freq and min(RGRF[LHS[jj]:LHS[jj+1],2]) == 0 and n_opp == 1:
                LGS.append(jj)
        LGS = np.array(LGS)

        RGS = []
        for jj in range(len(RHS)-1):
            n_opp = np.sum((LHS > RHS[jj]) & (LHS < RHS[jj+1]))
            if RHS[jj] > steady_time*freq and RHS[jj+1] - RHS[jj] > timemin*freq and RHS[jj+1] - RHS[jj] < timemax*freq and min(LGRF[RHS[jj]:RHS[jj+1],2]) == 0 and n_opp == 1:
                RGS.append(jj)
        RGS = np.array(RGS)

        # Compute COM work
        [LCW_pos,LCW_neg,RCW_pos,RCW_neg,LCOMdebug,RCOMdebug,BM] = COMPower_Work_walking(LGRF,RGRF,ang,speed,LHS,RHS,LGS,RGS,freq)

        # Note: for downhill (backwards walking) the participant faces the
        # opposite direction on the treadmill, so the left force plate is
        # the right leg and vice versa. The Side output is body-based.
        if tmpCond == 'Downhill':
            LPlateSide = 'Right'; RPlateSide = 'Left'
        else:
            LPlateSide = 'Left'; RPlateSide = 'Right'

        #______________________________________________________________
        # Debugging: Creation of dialog box for looking where foot contact are accurate
        answer = True # if data check is off.
        if priorDecision == 'good' and data_check == 1:
            print('Previously accepted, not asking again: ' + fName)
        elif data_check >= 1:
            makeVizPlotForce(LGRF, RGRF, LHS, RHS, LGS, RGS, downhill=(tmpCond == 'Downhill'))
            answer = askDataCheck()

            if answer == False:
                plt.close('all')
                print('Adding file to bad file list')
            else:
                # The figure is saved here, beside the code that drew it. The
                # block below is also reached with the data check off and on a
                # trial accepted in an earlier run, where no figure is open and
                # savefig would write out a blank one.
                saveFolder = fPath + 'TreadmillPlots'
                if os.path.exists(saveFolder) == False:
                  os.mkdir(saveFolder)
                plt.savefig(saveFolder + '/' + fName.split('.csv')[0] +'.png')

        # Record the decision straight away, inside the loop, so a run that
        # fails later keeps every decision made so far
        if answer is not None and (priorDecision == '' or data_check == 2):
            if answer == False:
                saveProcessingDecision(fPath, scriptName, entries[ii], 'bad',
                                       Subject=tmpSub, Config=tmpConfig,
                                       reason='rejected at the data check')
            else:
                saveProcessingDecision(fPath, scriptName, entries[ii], 'good',
                                       Subject=tmpSub, Config=tmpConfig)

        if answer == True:
            plt.close('all')
            print('Estimating point estimates \n')

            # Index through left force plate good strides
            for cc, jj in enumerate(LGS):
                    try:
                        # Compute force-based metrics
                        # Loading Rate: used for fit purposes, not injury
                        VALRs.append(calcVLR(LGRF[:,2], LHS[jj]+1, 150, timeToLoad, freq))
                        # Contact Time
                        CTs.append((LTO[jj] - LHS[jj])/freq)
                        # Stride time and distance: foot contact to the
                        # subsequent foot contact of the same foot
                        StrideTime.append((LHS[jj+1] - LHS[jj])/freq)
                        StrideDist.append((LHS[jj+1] - LHS[jj])/freq*abs(speed))
                        # Peak Medial/Lateral forces
                        PkMed.append(np.max(LMForce[LHS[jj]:LTO[jj]]))
                        PkLat.append(np.min(LMForce[LHS[jj]:LTO[jj]]))
                        # Braking and Propulsive Force Metrics
                        brakeImpulse.append(sum(i for i in LBrakeFilt[LHS[jj]:LTO[jj]] if i < 0)/freq) #sum all negative brake force vals
                        propImpulse.append(sum(i for i in LBrakeFilt[LHS[jj]:LTO[jj]] if i > 0)/freq) #sum all positive values
                        peakBrakeF.append(np.min(LBrakeFilt[LHS[jj]:LTO[jj]]))
                        COMWork_pos.append(LCW_pos[cc])
                        COMWork_neg.append(LCW_neg[cc])

                        # MoCap+ metrics
                        # Only for downhill metrics
                        if tmpCond == 'Downhill':
                            # Only compute ankle and foot metrics from stable kinematic data
                            # Peak Ankle Eversion Velocity: Fit Metric
                            idx20 = round(0.2*(LTO[jj] - LHS[jj])) + LHS[jj]
                            if sum(np.isnan(dat.RFootPosDetect[LHS[jj]-20:idx20])) == 0:
                                pAnkEvVel.append(abs(np.min(dat.RAnkleAngVel_Frontal[LHS[jj]-20:idx20])))
                            else:
                                pAnkEvVel.append(np.nan)

                            if sum(np.isnan(dat.RFootPosDetect[LHS[jj]:LTO[jj]])) == 0 and np.max(abs(dat.RightAnklePower[LHS[jj]:LHS[jj+1]])) < 2000:
                                # Ankle Work: Endurance/Health Metric
                                [pos_tmp,neg_tmp] = findPosNegWork(dat.RightAnklePower[LHS[jj]:LTO[jj]],freq)
                                AnkWork_pos.append(pos_tmp)
                                AnkWork_neg.append(neg_tmp)
                            else:
                                AnkWork_pos.append(np.nan)
                                AnkWork_neg.append(np.nan)
                        else:
                            pAnkEvVel.append(np.nan)
                            AnkWork_pos.append(np.nan)
                            AnkWork_neg.append(np.nan)

                        # Append study details
                        oSub.append(tmpSub)
                        oConfig.append(tmpConfig)
                        oSlope.append(tmpSlope)
                        oSesh.append(tmpOrder)
                        oSpeed.append(abs(speed))
                        oMass.append(BM)
                        Side.append(LPlateSide)
                    except:
                        print(LHS[jj])

            # Index through right force plate good strides
            for cc, jj in enumerate(RGS):
                    try:
                        # Compute force-based metrics
                        VALRs.append(calcVLR(RGRF[:,2], RHS[jj]+1, 150, timeToLoad, freq))
                        CTs.append((RTO[jj] - RHS[jj])/freq)
                        StrideTime.append((RHS[jj+1] - RHS[jj])/freq)
                        StrideDist.append((RHS[jj+1] - RHS[jj])/freq*abs(speed))
                        PkMed.append(np.max(RMForce[RHS[jj]:RTO[jj]]))
                        PkLat.append(np.min(RMForce[RHS[jj]:RTO[jj]]))
                        brakeImpulse.append(sum(i for i in RBrakeFilt[RHS[jj]:RTO[jj]] if i < 0)/freq)
                        propImpulse.append(sum(i for i in RBrakeFilt[RHS[jj]:RTO[jj]] if i > 0)/freq)
                        peakBrakeF.append(np.min(RBrakeFilt[RHS[jj]:RTO[jj]]))
                        COMWork_pos.append(RCW_pos[cc])
                        COMWork_neg.append(RCW_neg[cc])

                        # MoCap+ metrics not available for right force plate currently
                        pAnkEvVel.append(np.nan)
                        AnkWork_pos.append(np.nan)
                        AnkWork_neg.append(np.nan)

                        # Append study details
                        oSub.append(tmpSub)
                        oConfig.append(tmpConfig)
                        oSlope.append(tmpSlope)
                        oSesh.append(tmpOrder)
                        oSpeed.append(abs(speed))
                        oMass.append(BM)
                        Side.append(RPlateSide)
                    except:
                        print(RHS[jj])
            
        ### Append into DF and Save if save turned on ###
outcomes = pd.DataFrame({'Subject':list(oSub), 'Config': list(oConfig),'Slope': list(oSlope),'Speed': list(oSpeed), 'Order': list(oSesh),
                                     'Mass': list(oMass), 'Side': list(Side), 'CT':list(CTs), 'StrideTime': list(StrideTime), 'StrideDist': list(StrideDist), 'VALR': list(VALRs), 'pMF':list(PkMed), 'pLF':list(PkLat),
                                     'pBF': list(peakBrakeF), 'brakeImpulse': list(brakeImpulse), 'PropImp':list(propImpulse),
                                     'pAnkEvVel': list(pAnkEvVel), 'COMWork_pos': list(COMWork_pos), 'COMWork_neg': list(COMWork_neg),
                                     'AnkWork_pos':list(AnkWork_pos), 'AnkWork_neg':list(AnkWork_neg)})

# COM work per meter (cost of transport): stride work / stride distance [J/m]
outcomes['COMWork_pos_dis'] = outcomes['COMWork_pos']/outcomes['StrideDist']
outcomes['COMWork_neg_dis'] = outcomes['COMWork_neg']/outcomes['StrideDist']

            
outfileName = fPath + '0_TreadmillOutcomes.csv'

if save_on == 1 and data_check < 2:
    # Written fresh each run, never appended. Appending duplicates every row
    # when a study is re-processed after more data is collected, and a trial
    # rejected on a later pass would keep its old row alongside the rejection.
    outcomes.to_csv(outfileName, header=True, index = False)
    

