import pandas as pd
import random
import math
import numpy as np
import pandas as pd
import math
import random
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

seed = 2
random.seed(seed)

n_neigh = 3

method = 'knn'

fp = [49, 999]
fp_tau = [49, 929]
mice = [159, 689]
mpin = [49, 999]
saits = [159, 459]

common_index_st = 150
common_index_end = 459

fp_X_imputed = "impu_KDM_fp_realmiss1_ratio_0.0_seq_1000_period_10_win_50_tau_5_epoch_100.csv"

fp_X = pd.read_csv(fp_X_imputed, sep="\t", index_col=0).astype(float)

c_fp_X = fp_X.loc[common_index_st:common_index_end, :]

fp_tau_X_imputed = "impu_KDM_fp_tau_da5_realmiss_ratio_0.0_seq_1000_period_10_win_50_tau_d_epoch_100.csv"

fp_tau_X = pd.read_csv(fp_tau_X_imputed, sep="\t", index_col=0).astype(float)

c_fp_tau_X = fp_tau_X.loc[common_index_st:common_index_end, :]

mice_X_imputed = "impu_KDM_MICE_realmiss1_ratio_0.0_seq_1000_period_10_win_160.csv"

mice_X = pd.read_csv(mice_X_imputed, sep="\t", index_col=0).astype(float)

c_mice_X = mice_X.loc[common_index_st:common_index_end, :]

mpin_X_imputed = "impu_KDM_mpin_realmiss1_ratio_0.0_seq_1000_period_10_win_50_tau_5_epoch_200.csv"

mpin_X = pd.read_csv(mpin_X_imputed, sep="\t", index_col=0).astype(float)

c_mpin_X = mpin_X.loc[common_index_st:common_index_end, :]

saits_X_imputed = "impu_KDM_saits_realmiss_ratio_0.0_seq_1000_period_10_win_160_epoch_100.csv"

saits_X = pd.read_csv(saits_X_imputed, sep="\t", index_col=0).astype(float)

c_saits_X = saits_X.loc[common_index_st:common_index_end, :]

Y = pd.read_csv('APP_KDM_impute_Y.txt', sep=" ")

print(Y.shape)

c_Y = Y.loc[common_index_st:common_index_end, :].astype(float)

print(c_Y.shape)

c_fp_XY = pd.concat([c_fp_X, c_Y], axis=1).values
c_fp_tau_XY = pd.concat([c_fp_tau_X, c_Y], axis=1).values
c_mice_XY = pd.concat([c_mice_X, c_Y], axis=1).values
c_mpin_XY = pd.concat([c_mpin_X, c_Y], axis=1).values
c_saits_XY = pd.concat([c_saits_X, c_Y], axis=1).values


def get_localization_dist(radio_map, reference_points, fingprint_sample, ground_points):

    X_train = radio_map
    Y_train = reference_points
    X_test = fingprint_sample
    Y_test = ground_points
    if method == 'wknn':
        estimator = KNeighborsRegressor(n_neighbors=n_neigh, weights='distance')
    elif method == 'knn':
        estimator = KNeighborsRegressor(n_neighbors=n_neigh)


    # estimator = RandomForestRegressor(n_estimators=10)

    estimator.fit(X_train, Y_train)
    Y_pre = estimator.predict(X_test)

    # print(Y_pre[:3])
    # print(Y_test[:3])

    def dist(p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def compare_dist_between_two_points_list(pl1, pl2):
        sum_dist = sum(list(map(lambda x: dist(pl1[x], pl2[x]), range(len(pl1)))))
        avg_dist = sum_dist / float(len(pl1))
        return avg_dist

    avg_dist = compare_dist_between_two_points_list(Y_pre, Y_test)
    return avg_dist


def evaluate_data(data):

    data = data[:]

    random.shuffle(data)
    X = data[:,:1000]
    Y = data[:,-2:]

    # print('XY shape', X.shape, Y.shape)

    x_train = X[:int(len(X) * 0.8)]
    x_test = X[int(len(X) * 0.8):]

    y_train = Y[:int(len(Y) * 0.8)]
    y_test = Y[int(len(Y) * 0.8):]

    # radio_map = train_data[:, :100]
    # reference_point = train_data[:, -2:]
    # finger_samples = test_data[:, :100]
    # ground_points = test_data[:, -2:]

    # pos_res = get_localization_dist(radio_map, reference_point, finger_samples, ground_points)

    pos_res = get_localization_dist(x_train, y_train, x_test, y_test)


    return pos_res


fp_accuracy = evaluate_data(c_fp_XY)

fp_tau_accuracy = evaluate_data(c_fp_tau_XY)

mice_accuracy = evaluate_data(c_mice_XY)

mpin_accuracy = evaluate_data(c_mpin_XY)

saits_accuracy = evaluate_data(c_saits_XY)

print('fp accuracy:', fp_accuracy)
print('fp_tau_accuracy:', fp_tau_accuracy)
print('mice accuracy:', mice_accuracy)
print('mpin accuracy:', mpin_accuracy)
print('saits accuracy:', saits_accuracy)




"""
fp accuracy: 1.8806332073849148
fp_tau_accuracy: 1.5210447007632117
mice accuracy: 4.200761790103395
mpin accuracy: 1.6076682424638862
saits accuracy: 1.8684491763326059
"""
