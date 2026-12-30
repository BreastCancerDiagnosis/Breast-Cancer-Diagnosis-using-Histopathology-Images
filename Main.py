import numpy as np
import os
import cv2 as cv
from numpy import matlib
from sklearn.decomposition import PCA
from FLO import FLO
from FNOA import FNOA
from GBOA import GBOA
from Global_Vars import Global_Vars
from MOA import MOA
from Model_CAST_EfficientNet import Model_CAST_EfficientNet
from Model_CNN import Model_CNN
from Model_CNN_ViT import Model_CNN_ViT
from Model_Densenet121 import Model_DenseNet121
from Objective_Function import objfun
from PlotResults import *
from Proposed import Proposed

# Read Dataset 1
an = 0
if an == 1:
    fold = os.listdir('./Dataset/Dataset 1/')
    Images = []
    Target = []
    for n in range(len(fold) - 1):
        in_fold = os.listdir('./Dataset/Dataset 1/' + fold[n])
        for m in range(len(in_fold)):
            sub_fold = os.listdir('./Dataset/Dataset 1/' + fold[n] + '/' + in_fold[m])
            for z in range(7):#len(sub_fold)
                if z <= len(sub_fold) and z <= 100:
                    print(n, m, z)
                    filename = './Dataset/Dataset 1/' + fold[n] + '/' + in_fold[m] + '/' + sub_fold[z]
                    img = cv.imread(filename)
                    img = cv.resize(img, (256, 256))
                    img = np.uint8(img)

                    # cv.imshow('Image', img)
                    # cv.waitKey(0)
                    Images.append(img)
                    Target.append(m)
    Targets = np.asarray(Target)
    np.save('Images_1.npy', Images)
    np.save('Target_1.npy', Targets.reshape(-1, 1))

# Read Dataset 2
an = 0
if an == 1:
    fold = os.listdir('./Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/')
    Images = []
    Target = []
    for n in range(len(fold)):
        print(n)
        if os.path.isdir('./Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/' + fold[n]):
            in_fold = os.listdir('./Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/' + fold[n])
            for m in range(len(in_fold)):
                if os.path.isdir('./Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/' + fold[n] + '/' + in_fold[m]):
                    sub_fold = os.listdir('./Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/' + fold[n] + '/' + in_fold[m])
                    for o in range(len(sub_fold)):
                        sub_fold1 = os.listdir('./Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/' + fold[n] + '/' + in_fold[m] + '/' +  sub_fold[o])
                        for p in range(len(sub_fold1)):
                            sub_fold2 = os.listdir(
                                './Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/' + fold[n] + '/' + in_fold[m] + '/' + sub_fold[o]+ '/' + sub_fold1[p])
                            for q in range(len(sub_fold2)):
                                sub_fold3 = os.listdir(
                                    './Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/' + fold[n] + '/' + in_fold[m] + '/' + sub_fold[o] + '/' +
                                    sub_fold1[p] + '/' +  sub_fold2[q])
                                for r in range(len(sub_fold3)):
                                    filename = './Dataset/Dataset 2/BreaKHis_v1/histology_slides/breast/' + fold[n] + '/' + in_fold[m] + '/' + sub_fold[o] + '/' + sub_fold1[p] + '/' + sub_fold2[q] + '/' + sub_fold3[r]
                                    img = cv.imread(filename)
                                    img = cv.resize(img, (256, 256))
                                    img = np.uint8(img)
                                    Images.append(img)
                                    if n == 0:
                                        Target.append(n)
                                    else:
                                        Target.append(1)
    Tar = np.asarray(Target)
    np.save('Images_2.npy', Images)
    np.save('Target_2.npy', Tar.reshape(-1, 1))

no_of_dataset = 2

# Preprocessing
an = 0
if an == 1:
    for m in range(no_of_dataset):
        Images = np.load('Images_'+str(m+1)+'.npy', allow_pickle=True)
        Stain_img = []
        CLAHE_img = []
        Preprocessed = []
        for n in range(len(Images)):
            print(m, n)
            img = Images[n]
            img1 = img.astype(np.float32)
            img1[img1 == 0] = 1  # Avoid division by zero
            img1 - np.log(img1 / 255)
            reshaped_od = img1.reshape((-1, 3))
            pca = PCA(n_components=2)
            pca.fit(reshaped_od)
            stain_matrix = pca.components_.T
            stains = np.dot(reshaped_od, np.linalg.pinv(stain_matrix).T)
            stains = stains.reshape(img1.shape[0], img1.shape[1], -1)
            target_means = np.array([0.5, 0.5])
            target_stds = np.array([0.2, 0.2])
            stains_normalized = (stains - np.mean(stains, axis=(0, 1))) / np.std(stains, axis=(0, 1))
            stains_normalized = stains_normalized * target_stds + target_means
            od_normalized = np.dot(stains_normalized.reshape((-1, 2)), stain_matrix.T)
            od_normalized = od_normalized.reshape(img1.shape)
            img_reconstructed = np.exp(-od_normalized)
            img_reconstructed = np.clip(img_reconstructed, 0, 1)
            img_reconstructed = (img_reconstructed * 255).astype(np.uint8)
            clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

            # Apply CLAHE to the image
            image_bw = cv.cvtColor(img_reconstructed, cv.COLOR_BGR2GRAY)
            image_bw1 = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            cl_img = clahe.apply(image_bw)
            cl_img1 = clahe.apply(image_bw1)
            # cv.imshow('Image', img)
            # cv.imshow('Reconstructed Image', img_reconstructed)
            # cv.imshow('cl_img Image', cl_img)
            # cv.waitKey(0)
            Preprocessed.append(cl_img)
            Stain_img.append(img_reconstructed)
            CLAHE_img.append(cl_img1)
        np.save('Stain_Images_'+str(m+1)+'.npy', Stain_img)
        np.save('CLAHE_Images_'+str(m+1)+'.npy', CLAHE_img)
        np.save('Preprocessed_Images_'+str(m+1)+'.npy', Preprocessed)

# Optimization for Classification
an = 0
if an == 1:
    for n in range(no_of_dataset):
        Target = np.load('Target_'+str(n+1)+'.npy', allow_pickle=True)
        Images = np.load('Preprocessed_Images_'+str(n+1)+'.npy', allow_pickle=True)
        Global_Vars.Feat = Images
        Global_Vars.Target = Target
        Npop = 10  # no of population
        Chlen = 4  # chromosome length
        xmin = matlib.repmat([5, 0.01, 5, 0.01], Npop, 1)  # minimum length
        xmax = matlib.repmat([255, 0.99, 255, 0.99], Npop, 1)  # maximum length
        initsol = np.zeros(xmax.shape)  # initial solution
        for p1 in range(Npop):
            for p2 in range(Chlen):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        fname = objfun  # objective function
        Max_iter = 50  # maximum iterations

        print("FLO...")
        [bestfit1, fitness1, bestsol1, time1] = FLO(initsol, fname, xmin, xmax, Max_iter)  # FLO

        print("FNOA...")
        [bestfit2, fitness2, bestsol2, time2] = FNOA(initsol, fname, xmin, xmax, Max_iter)  # FNOA

        print("GBOA...")
        [bestfit3, fitness3, bestsol3, time3] = GBOA(initsol, fname, xmin, xmax, Max_iter)  # GBOA

        print("MOA...")
        [bestfit4, fitness4, bestsol4, time4] = MOA(initsol, fname, xmin, xmax, Max_iter)  # MOA

        print("Proposed..")
        [bestfit5, fitness5, bestsol5, time5] = Proposed(initsol, fname, xmin, xmax, Max_iter)  # Proposed

        BestSol = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
        np.save('BestSol_'+str(n+1)+'.npy', BestSol)

# Classification
an = 0
if an == 1:
    Evaluate = []
    for n in range(no_of_dataset):
        bests = np.load('BestSol_'+str(n+1)+'.npy', allow_pickle=True)
        Target = np.load('Target_'+str(n+1)+'.npy', allow_pickle=True)
        Feature = np.load('Preprocessed_Images_'+str(n+1)+'.npy', allow_pickle=True)
        EVAL = []
        No_of_Epochs = [20, 40, 60, 80, 100]
        learnper = round(Feature.shape[0] * 0.75)
        Train_Data = Feature[:learnper, :]
        Train_Target = Target[:learnper, :]
        Test_Data = Feature[learnper:, :]
        Test_Target = Target[learnper:, :]
        for i in range(len(No_of_Epochs)):
            Eval = np.zeros((10, 25))
            for j in range(bests.shape[1]):
                sol = bests[j]
                Eval[j, :], Pred1 = Model_CAST_EfficientNet(Train_Data, Train_Target, Test_Data, Test_Target, No_of_Epochs[i], sol)
            Eval[5, :], Pred2 = Model_CNN(Train_Data, Train_Target, Test_Data, Test_Target, No_of_Epochs[i])
            Eval[6, :], Pred3 = Model_CNN_ViT(Train_Data, Train_Target, Test_Data, Test_Target, No_of_Epochs[i])
            Eval[7, :], Pred4 = Model_DenseNet121(Train_Data, Train_Target, Test_Data, Test_Target, No_of_Epochs[i])
            Eval[8, :], Pred5 = Model_CAST_EfficientNet(Train_Data, Train_Target, Test_Data, Test_Target, No_of_Epochs[i])
            Eval[9, :] = Eval[4, :]
            EVAL.append(Eval)
        Evaluate.append(EVAL)
    np.save('Eval_all.npy', Evaluate)



plotConvResults()
plot_Results()
Table()
Plot_ROC_Curve()
Sample_Images()