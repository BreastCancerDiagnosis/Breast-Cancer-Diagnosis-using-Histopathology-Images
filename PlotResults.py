import numpy as np
from matplotlib import pyplot as plt
from prettytable import PrettyTable
from sklearn.metrics import roc_curve, confusion_matrix
from itertools import cycle
import cv2 as cv

def Statistical(data):
    Min = np.min(data)
    Max = np.max(data)
    Mean = np.mean(data)
    Median = np.median(data)
    Std = np.std(data)
    return np.asarray([Min, Max, Mean, Median, Std])


def plotConvResults():
    # matplotlib.use('TkAgg')
    for n in range(2):
        Fitness = np.load('Fitness.npy', allow_pickle=True)[n]
        Algorithm = ['TERMS', 'FLO', 'FNOA', 'GBOA', 'MOA', 'Proposed']
        Terms = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
        Conv_Graph = np.zeros((len(Algorithm) - 1, len(Terms)))
        for j in range(len(Algorithm) - 1):  # for 5 algms
            Conv_Graph[j, :] = Statistical(Fitness[j, :])

        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
        print('-------------------------------------------------- Dataset-', str(n + 1), 'Statistical Analysis  ',
              '--------------------------------------------------')
        print(Table)

        fig = plt.figure()
        ax = fig.add_axes([0.15, 0.15, 0.7, 0.7])
        fig.canvas.manager.set_window_title('Convergence Curve')
        length = np.arange(Fitness.shape[1])
        plt.plot(length, Fitness[0, :], color='r', linewidth=3, marker='*', markerfacecolor='red',
                 markersize=12, label='FLO-CAST-AENet')
        plt.plot(length, Fitness[1, :], color='g', linewidth=3, marker='*', markerfacecolor='green',
                 markersize=12, label='FNOA-CAST-AENet')
        plt.plot(length, Fitness[2, :], color='b', linewidth=3, marker='*', markerfacecolor='blue',
                 markersize=12, label='GBOA-CAST-AENet')
        plt.plot(length, Fitness[3, :], color='m', linewidth=3, marker='*', markerfacecolor='magenta',
                 markersize=12, label='MOA-CAST-AENet')
        plt.plot(length, Fitness[4, :], color='k', linewidth=3, marker='*', markerfacecolor='black',
                 markersize=12, label='UAP-MOA-CAST-AENet')
        plt.xlabel('No. of Iteration', fontname="Arial", fontsize=12, fontweight='bold', color='k')
        plt.ylabel('Cost Function', fontname="Arial", fontsize=12, fontweight='bold', color='k')
        plt.legend(loc=1)
        plt.savefig("./Results/Dataset-%s-Conv.png" % (n + 1))
        plt.show()


def plot_Results():
    eval = np.load('Evaluate_all.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 Score',
             'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM', 'BM', 'MK', 'LR+', 'LR-', 'DOR', 'Prevalence']
    Algorithm = ['FLO-CAST-AENet', 'FNOA-CAST-AENet', 'GBOA-CAST-AENet', 'MOA-CAST-AENet', 'UAP-MOA-CAST-AENet']
    # Method = ['Ridge', 'MLP', 'DCRF', 'Ensemble', 'URV-ABO-Ada-EnsML']
    Graph_Terms = [0, 1, 2, 3]
    bar_width = 0.15
    colors = ['#9b5de5', '#218380', '#ef233c']
    Classifier = ['CNN', 'CNN-ViT', 'DenseNet121', 'CAST-ENet', 'UAP-MOA-CAST-AENet']
    Epochs = [50, 100, 150, 200, 250]
    for i in range(eval.shape[0]):
        Graph = np.zeros((eval.shape[1], eval.shape[2]))
        for j in range(len(Graph_Terms)):
            for k in range(eval.shape[1]):
                for l in range(eval.shape[2]):
                    if j == 9:
                        Graph[k, l] = eval[i, k, l, Graph_Terms[j] + 4]
                    else:
                        Graph[k, l] = eval[i, k, l, Graph_Terms[j] + 4]

            fig = plt.figure(figsize=(10, 6))
            ax = fig.add_axes([0.12, 0.25, 0.8, 0.65])
            fig.canvas.manager.set_window_title('Method Comparison of No. of Epochs')
            X = np.arange(len(Epochs))
            bars1 = ax.bar(X + 0.00, Graph[:, 0], color='y', edgecolor='w', width=0.15, label=Algorithm[0])
            ax.bar_label(container=bars1, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 0]],
                         fontweight='bold', padding=5)
            bars2 = ax.bar(X + 0.15, Graph[:, 1], color='c', edgecolor='w', width=0.15, label=Algorithm[1])
            ax.bar_label(container=bars2, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 1]],
                         fontweight='bold', padding=5)
            bars3 = ax.bar(X + 0.30, Graph[:, 2], color='#9b5de5', edgecolor='w', width=0.15, label=Algorithm[2])
            ax.bar_label(container=bars3, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 2]],
                         fontweight='bold', padding=5)
            bars4 = ax.bar(X + 0.45, Graph[:, 3], color='#218380', edgecolor='w', width=0.15, label=Algorithm[3])
            ax.bar_label(container=bars4, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 3]],
                         fontweight='bold', padding=5)
            bars5 = ax.bar(X + 0.60, Graph[:, 4], color='#ef233c', edgecolor='w', width=0.15, label=Algorithm[4])
            ax.bar_label(container=bars5, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 4]],
                         fontweight='bold', padding=5)

            # Customizations
            plt.xticks(X + bar_width * 1.5, ['20', '40', '60', '80', '100'], fontname="Arial", fontsize=12,
                       fontweight='bold', color='k')
            plt.xlabel('No. of Epochs', fontname="Arial", fontsize=12, fontweight='bold', color='k')
            plt.ylabel(Terms[Graph_Terms[j]], fontname="Arial", fontsize=12, fontweight='bold', color='k')
            plt.yticks(fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')

            # Remove axes outline
            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)
            plt.gca().spines['left'].set_visible(False)
            plt.gca().spines['bottom'].set_visible(True)

            # # Adjusted custom circular legend placement (with space from figure edges)
            plt.figtext(0.05, 0.08, '01', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='y', edgecolor='white'))
            plt.figtext(0.09, 0.12, Algorithm[0], fontsize=8, fontweight='bold', color='k', ha='left')
            plt.figtext(0.09, 0.08, Algorithm[0], fontsize=8, ha='left')

            # # Adjusted custom circular legend placement (with space from figure edges)
            plt.figtext(0.22, 0.08, '02', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='c', edgecolor='white'))
            plt.figtext(0.26, 0.12, Algorithm[1], fontsize=8, fontweight='bold', color='k', ha='left')
            plt.figtext(0.26, 0.08, Algorithm[1], fontsize=8, ha='left')

            # # Adjusted custom circular legend placement (with space from figure edges)
            plt.figtext(0.41, 0.08, '03', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='#9b5de5', edgecolor='white'))
            plt.figtext(0.45, 0.12, Algorithm[2], fontsize=8, fontweight='bold', color='k', ha='left')
            plt.figtext(0.45, 0.08, Algorithm[2], fontsize=8, ha='left')

            # Circle 4 (ResUNet)
            plt.figtext(0.61, 0.08, '04', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='#218380', edgecolor='white'))
            plt.figtext(0.65, 0.12, Algorithm[3], fontsize=8, fontweight='bold', color='k', ha='left')
            plt.figtext(0.65, 0.08, Algorithm[3], fontsize=8, ha='left')

            # Circle 5 (Proposed)
            plt.figtext(0.80, 0.08, '05', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='#ef233c', edgecolor='white'))
            plt.figtext(0.84, 0.12, Algorithm[4], fontsize=8, fontweight='bold', color='k', ha='left')
            plt.figtext(0.84, 0.08, Algorithm[4], fontsize=8, ha='left')

            # Adjust layout to ensure the custom legend fits and leaves space around the plot
            plt.tight_layout()
            plt.subplots_adjust(bottom=0.3)  # Add space at the bottom for the legend
            path = "./Results/Dataset-%s-%s-Alg_bar.png" % (i + 1, Terms[Graph_Terms[j]])
            plt.savefig(path)
            plt.show()

            fig = plt.figure(figsize=(10, 6))
            ax = fig.add_axes([0.12, 0.25, 0.8, 0.65])
            fig.canvas.manager.set_window_title('Method Comparison of No. of Epochs')
            X = np.arange(len(Epochs))
            bars1 = ax.bar(X + 0.00, Graph[:, 5], color='y', edgecolor='w', width=0.15, label=Classifier[0])
            ax.bar_label(container=bars1, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 5]],
                         fontweight='bold', padding=5)
            bars2 = ax.bar(X + 0.15, Graph[:, 6], color='c', edgecolor='w', width=0.15, label=Classifier[1])
            ax.bar_label(container=bars2, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 6]],
                         fontweight='bold', padding=5)
            bars3 = ax.bar(X + 0.30, Graph[:, 7], color='#9b5de5', edgecolor='w', width=0.15, label=Classifier[2])
            ax.bar_label(container=bars3, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 7]],
                         fontweight='bold', padding=5)
            bars4 = ax.bar(X + 0.45, Graph[:, 8], color='#218380', edgecolor='w', width=0.15, label=Classifier[3])
            ax.bar_label(container=bars4, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 8]],
                         fontweight='bold', padding=5)
            bars5 = ax.bar(X + 0.60, Graph[:, 4], color='#ef233c', edgecolor='w', width=0.15, label=Classifier[4])
            ax.bar_label(container=bars5, size=10, label_type='edge', labels=[f'{x:.0f}' for x in Graph[:, 4]],
                         fontweight='bold', padding=5)

            # Customizations
            plt.xticks(X + bar_width * 1.5, ['20', '40', '60', '80', '100'], fontname="Arial", fontsize=12,
                       fontweight='bold', color='k')
            plt.xlabel('No. of Epochs', fontname="Arial", fontsize=12, fontweight='bold', color='k')
            plt.ylabel(Terms[Graph_Terms[j]], fontname="Arial", fontsize=12, fontweight='bold', color='k')
            plt.yticks(fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')

            # Remove axes outline
            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)
            plt.gca().spines['left'].set_visible(False)
            plt.gca().spines['bottom'].set_visible(True)

            # # Adjusted custom circular legend placement (with space from figure edges)
            plt.figtext(0.05, 0.08, '01', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='y', edgecolor='white'))
            plt.figtext(0.09, 0.12, Classifier[0], fontsize=9, fontweight='bold', color='k', ha='left')
            plt.figtext(0.09, 0.08, Classifier[0], fontsize=9, ha='left')

            # # Adjusted custom circular legend placement (with space from figure edges)
            plt.figtext(0.21, 0.08, '02', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='c', edgecolor='white'))
            plt.figtext(0.25, 0.12, Classifier[1], fontsize=9, fontweight='bold', color='k', ha='left')
            plt.figtext(0.25, 0.08, Classifier[1], fontsize=9, ha='left')

            # # Adjusted custom circular legend placement (with space from figure edges)
            plt.figtext(0.41, 0.08, '03', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='#9b5de5', edgecolor='white'))
            plt.figtext(0.45, 0.12, Classifier[2], fontsize=9, fontweight='bold', color='k', ha='left')
            plt.figtext(0.45, 0.08, Classifier[2], fontsize=9, ha='left')

            # Circle 4 (ResUNet)
            plt.figtext(0.61, 0.08, '04', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='#218380', edgecolor='white'))
            plt.figtext(0.65, 0.12, Classifier[3], fontsize=9, fontweight='bold', color='k', ha='left')
            plt.figtext(0.65, 0.08, Classifier[3], fontsize=9, ha='left')

            # Circle 5 (Proposed)
            plt.figtext(0.80, 0.08, '05', fontsize=30, ha='center', color='white',
                        bbox=dict(boxstyle='circle', facecolor='#ef233c', edgecolor='white'))
            plt.figtext(0.84, 0.12, Classifier[4], fontsize=9, fontweight='bold', color='k', ha='left')
            plt.figtext(0.84, 0.08, Classifier[4], fontsize=9, ha='left')

            # Adjust layout to ensure the custom legend fits and leaves space around the plot
            plt.tight_layout()
            plt.subplots_adjust(bottom=0.3)  # Add space at the bottom for the legend
            path = "./Results/Dataset-%s-%s-mod_bar.png" % (i + 1, Terms[Graph_Terms[j]])
            plt.savefig(path)
            plt.show()


def Table():
    eval = np.load('Eval_all.npy', allow_pickle=True)
    Algorithm = ['TERMS/Batch Size', 'FLO', 'FNOA', 'GBOA', 'MOA', 'Proposed']
    Method = ['TERMS/Batch Size', 'REF1', 'REF3', 'REF6', 'AST-AENet', 'Proposed']

    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 Score',
             'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM', 'BM', 'MK', 'LR+', 'LR-', 'DOR', 'Prevalence']
    Table_Terms = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 18, 19]
    table_terms = [Terms[i] for i in Table_Terms]
    Batch_size = [4, 16, 32, 64, 128]
    for i in range(eval.shape[0]):
        for k in range(len(Table_Terms)):
            value = eval[i, :, :, 4:]

            Table = PrettyTable()
            Table.add_column(Algorithm[0], Batch_size)
            for j in range(len(Algorithm) - 1):
                Table.add_column(Algorithm[j + 1], value[:, j, k])
            print('------------------------------- Dataset- ', i + 1, table_terms[k], '  Algorithm Comparison',
                  '---------------------------------------')
            print(Table)

            Table = PrettyTable()
            Table.add_column(Method[0], Batch_size)
            for j in range(len(Method) - 1):
                Table.add_column(Method[j + 1], value[:, len(Algorithm) + j - 1, k])
            print('------------------------------- Dataset- ', i + 1, table_terms[k], '  Classifier Comparison',
                  '---------------------------------------')
            print(Table)


def Plot_ROC_Curve():
    lw = 2
    cls = ['CNN', 'CNN-ViT', 'DenseNet121', 'CAST-ENet', 'UAP-MOA-CAST-AENet']
    for a in range(2):  # For 2 Datasets
        Actual = np.load('Target_'+str(a+1)+'.npy', allow_pickle=True).astype('int')
        colors = cycle(["blue", "darkorange", "cornflowerblue", "deeppink", "black"])  # "aqua",
        for i, color in zip(range(5), colors):  # For all classifiers
            Predicted = np.load('Y_Score_'+str(a+1)+'.npy', allow_pickle=True)[i]
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(), Predicted.ravel())
            plt.plot(
                false_positive_rate1,
                true_positive_rate1,
                color=color,
                lw=lw,
                label=cls[i], )

        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.title('Accuracy')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        path1 = "./Results/Dataset_%s_ROC.png" % (a + 1)
        plt.savefig(path1)
        plt.show()


def Sample_Images():
    for n in range(2):
        Orig = np.load('Images_'+str(n+1)+'.npy', allow_pickle=True)
        Stain_Images = np.load('Stain_Images_'+str(n+1)+'.npy', allow_pickle=True)
        CLAHE_Images = np.load('CLAHE_Images_'+str(n+1)+'.npy', allow_pickle=True)
        Preprocessed_Images = np.load('Preprocessed_Images_'+str(n+1)+'.npy', allow_pickle=True)
        ind = [1, 10, 15, 20, 25, 30]
        for i in range(len(ind)):
            fig, ax = plt.subplots(1, 4)
            plt.suptitle("Sample Images from Dataset "+ str(n+1))
            plt.subplot(1, 4, 1)
            plt.title('Original Image')
            plt.imshow(Orig[ind[i]])
            plt.subplot(1, 4, 2)
            plt.title('Stain_Images')
            plt.imshow(Stain_Images[ind[i]])
            plt.subplot(1, 4, 3)
            plt.title('CLAHE_Images')
            plt.imshow(CLAHE_Images[ind[i]])
            plt.subplot(1, 4, 4)
            plt.title('Preprocessed_Images')
            plt.imshow(Preprocessed_Images[ind[i]])
            # plt.subplot(2, 3, 5)
            # plt.title('Image-5')
            # plt.imshow(Orig[ind[4]])
            # plt.subplot(2, 3, 6)
            # plt.title('Image-6')
            # plt.imshow(Orig[ind[5]])
            plt.show()
            # cv.imwrite('./Results/Image_Results/' + 'Dataset- ' + str(n + 1) + 'Original-Image- ' + str(i + 1) + '.png', Orig[ind[i]])
            # cv.imwrite('./Results/Image_Results/' + 'Dataset- ' + str(n + 1) + 'Stain-Image- ' + str(i + 1) + '.png', Stain_Images[ind[i]])
            # cv.imwrite('./Results/Image_Results/' + 'Dataset- ' + str(n + 1) + 'CLAHE Image- ' + str(i + 1) + '.png', CLAHE_Images[ind[i]])
            # cv.imwrite('./Results/Image_Results/' + 'Dataset- ' + str(n + 1) + 'Preprocessed Image- ' + str(i + 1) + '.png', Preprocessed_Images[ind[i]])



if __name__ == '__main__':
    plotConvResults()
    plot_Results()
    Table()
    Plot_ROC_Curve()
    Sample_Images()
