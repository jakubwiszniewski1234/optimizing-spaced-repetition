import datetime
import glob
import time

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, roc_auc_score, accuracy_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from scipy.sparse import load_npz, hstack, csr_matrix
from collections import defaultdict
import pandas as pd
import pywFM
import argparse
import numpy as np
import os
import sys

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from joblib import Parallel, delayed
import dataio
import json

from gpu_fm import GPUFMClassifier

# Use RAPIDS/cuML when installed with a working CUDA device; keep CPU support.
try:
	import cupy as cp
	from cupyx.scipy.sparse import csr_matrix as cupy_csr_matrix
	from cuml.linear_model import LogisticRegression as CudaLogisticRegression
	CUDA_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0
	print("CUDA AVAILABLE")
except Exception as e:
	print("CUDA NOT AVAILABLE\n\n", e, "\n")
	CUDA_AVAILABLE = False

# Location of libFM's compiled binary file
os.environ['LIBFM_PATH'] = os.path.join(os.path.dirname(__file__),
                                        'libfm/bin/')

parser = argparse.ArgumentParser(description='Run DAS3H and other student models.')
parser.add_argument('X_file', type=str, nargs='?')
parser.add_argument('--dataset', type=str, nargs='?', default='assistments12')
parser.add_argument('--generalization', type=str, nargs='?', default='strongest')
parser.add_argument('--d', type=int, nargs='?')
parser.add_argument('--C', type=float, nargs='?', default=1.)
parser.add_argument('--grid_search', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--feature_grouping', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--iter', type=int, nargs='?', default=300)
parser.add_argument('--users', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--items', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--skills', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--wins', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--fails', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--attempts', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--tw_kc', type=bool, nargs='?', const=True, default=False)
parser.add_argument('--tw_items', type=bool, nargs='?', const=True, default=False)
options = parser.parse_args()

experiment_args = vars(options)
today = datetime.datetime.now() # save date of experiment
DATASET_NAME = options.dataset
CSV_FOLDER = dataio.build_new_paths(DATASET_NAME)

# Build legend
short_legend, full_legend, latex_legend, active_agents = dataio.get_legend(experiment_args)

EXPERIMENT_FOLDER = os.path.join(CSV_FOLDER, options.generalization, "results", short_legend)
dataio.prepare_folder(EXPERIMENT_FOLDER)

# Load sparsely encoded datasets
# X = csr_matrix(load_npz(options.X_file), dtype="float32")
X = load_npz(options.X_file).tocsr()
#y = X[:, ].toarray().flatten()
y = X[:, 3].toarray().ravel().astype(np.int32)
X = X[:, 4:].astype(np.float64)
qmat = load_npz(os.path.join(CSV_FOLDER, "q_mat.npz"))

# FM parameters
params = {
    'task': 'classification',
    'num_iter': options.iter,
    'rlog': True,
    'learning_method': 'mcmc',
    'k2': options.d
}

def evaluate_logistic_c(c, X_train, y_train, X_test, y_test, max_iter):
	y_pred_test = predict_logistic(c, X_train, y_train, X_test, y_test, max_iter)
	return (
		c,
		roc_auc_score(y_test, y_pred_test),
		np.sqrt(mean_squared_error(y_test, y_pred_test)),
		log_loss(y_test, y_pred_test),
		accuracy_score(y_test, np.round(y_pred_test))
	)


def predict_logistic(c, X_train, y_train, X_test, y_test, max_iter):
	"""Fit logistic regression on CUDA if available, otherwise use sklearn."""
	global CUDA_AVAILABLE
	if CUDA_AVAILABLE:
		try:
			scaler = MaxAbsScaler(copy=True).fit(X_train)
			X_train_gpu = cupy_csr_matrix(scaler.transform(X_train))
			X_test_gpu = cupy_csr_matrix(scaler.transform(X_test))
			model = CudaLogisticRegression(C=c, max_iter=max_iter, output_type='numpy')
			model.fit(X_train_gpu, cp.asarray(y_train))
			predictions = model.predict_proba(X_test_gpu)[:, 1]
			if isinstance(predictions, cp.ndarray):
				predictions = cp.asnumpy(predictions)
			return np.asarray(predictions)
		except Exception as exc:
			print('CUDA logistic regression failed; using CPU instead:', exc)
			CUDA_AVAILABLE = False

	pipe = Pipeline([
		('maxabs', MaxAbsScaler(copy=False)),
		('lr', LogisticRegression(solver="saga", max_iter=max_iter, C=c))
	])
	pipe.fit(X_train, y_train)
	return pipe.predict_proba(X_test)[:, 1]

if options.grid_search:
	dict_of_auc = defaultdict(lambda: [])
	dict_of_rmse = defaultdict(lambda: [])
	dict_of_nll = defaultdict(lambda: [])
	dict_of_acc = defaultdict(lambda: [])
	list_of_elapsed_times = []

# Define array of grouping variables
if options.feature_grouping:
	with open(CSV_FOLDER+'/config.json') as json_file:
		config = json.load(json_file)
	arr_of_grouping = []
	group_id = 0
	if options.users:
		arr_of_grouping.extend([group_id for i in range(config["n_users"])])
		group_id += 1
	if options.items:
		arr_of_grouping.extend([group_id for i in range(config["n_items"])])
		group_id += 1
	if options.skills:
		arr_of_grouping.extend([group_id for i in range(config["n_skills"])])
		group_id += 1
	if options.wins:
		if options.tw_kc: # we group all win features together, regardless of the tw
			arr_of_grouping.extend([group_id for i in range(5*config["n_skills"])])
			group_id += 1
		else:
			arr_of_grouping.extend([group_id for i in range(config["n_skills"])])
			group_id += 1
	if options.fails: # to change if we allow for fails + tw
		arr_of_grouping.extend([group_id for i in range(config["n_skills"])])
		group_id += 1
	if options.attempts:
		if options.tw_kc: # we group all attempt features together, regardless of the tw
			arr_of_grouping.extend([group_id for i in range(5*config["n_skills"])])
			group_id += 1
		else:
			arr_of_grouping.extend([group_id for i in range(config["n_skills"])])
			group_id += 1
	arr_of_grouping = np.array(arr_of_grouping)

for i, folds_file in enumerate(sorted(glob.glob(os.path.join(CSV_FOLDER, options.generalization, "folds/test_fold*.npy")))):
	dataio.prepare_folder(os.path.join(EXPERIMENT_FOLDER, str(i)))
	dt = time.time()
	test_ids = np.load(folds_file)
	train_mask = np.ones(X.shape[0], dtype=bool)    
	train_mask[test_ids] = False
 
	X_train = X[train_mask, :].tocsr()
	y_train = y[train_mask]
	X_test = X[~train_mask, :].tocsr()
	y_test = y[~train_mask]
 
 
	# X_train = X[train_ids,1:]
	# y_train = y[train_ids]
	# X_test = X[test_ids,1:]
	# y_test = y[test_ids]
 

	if options.grid_search:
		if options.d == 0:
			c_values = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
			for c in c_values:
				print('fitting for c={}...'.format(c))
			if CUDA_AVAILABLE:
				# Multiple processes competing for one GPU are usually slower.
				results = [
					evaluate_logistic_c(c, X_train, y_train, X_test, y_test, options.iter)
					for c in c_values
				]
			else:
				results = Parallel(n_jobs=-1)(
					delayed(evaluate_logistic_c)(c, X_train, y_train, X_test, y_test, options.iter)
					for c in c_values
				)
			for c, auc, rmse, nll, acc in results:
				dict_of_auc[c].append(auc)
				dict_of_rmse[c].append(rmse)
				dict_of_nll[c].append(nll)
				dict_of_acc[c].append(acc)
			list_of_elapsed_times.append(np.around(time.time() - dt,3))
		else:
			for meta_value in ["no grouping","feature grouping"]:
				if meta_value == "no grouping":
					grouping = None
				else:
					grouping = arr_of_grouping
				print('fitting with {}...'.format(meta_value))
				transformer = MaxAbsScaler().fit(X_train)
				fm = pywFM.FM(**params)
				model = fm.run(transformer.transform(X_train).tocsr(), y_train,
							   transformer.transform(X_test).tocsr(), y_test)
				y_pred_test = np.array(model.predictions)
				dict_of_auc[meta_value].append(roc_auc_score(y_test, y_pred_test))
				dict_of_rmse[meta_value].append(np.sqrt(mean_squared_error(y_test, y_pred_test)))
				dict_of_nll[meta_value].append(log_loss(y_test, y_pred_test))
				dict_of_acc[meta_value].append(accuracy_score(y_test, np.round(y_pred_test)))
			list_of_elapsed_times.append(np.around(time.time() - dt,3))
	else:
		if options.d == 0:
			print("Liczba klas do wytrenowania:", len(np.unique(y_train)))
			print('fitting...')
			print("Preparing to fit logistic regression")
			y_pred_test = predict_logistic(
				options.C, X_train, y_train, X_test, y_test, options.iter
			)
			print("Logistic regression fitted")
		else:
			print(f"d={options.d}")
			if options.feature_grouping:
				grouping = arr_of_grouping
			else:
				grouping = None
			
			transformer = MaxAbsScaler(copy=False).fit(X_train)

			X_train_scaled = transformer.transform(X_train).tocsr()
			X_test_scaled = transformer.transform(X_test).tocsr()

			fm = GPUFMClassifier(
				n_factors=options.d,
				epochs=options.iter,
				lr=1e-2,
				device="cuda",
			)

			fm.fit(X_train_scaled, y_train)
			y_pred_test = fm.predict_proba(X_test_scaled)
			rlog_path = os.path.join(
				EXPERIMENT_FOLDER, str(i), "rlog.csv"
			)
			fm.rlog.to_csv(rlog_path, index=False)
		
		print(y_test)
		print(y_pred_test)
		ACC = accuracy_score(y_test, np.round(y_pred_test))
		AUC = roc_auc_score(y_test, y_pred_test)
		print('auc', AUC)
		NLL = log_loss(y_test, y_pred_test)
		print('nll', NLL)
		RMSE = np.sqrt(mean_squared_error(y_test,y_pred_test))

		elapsed_time = np.around(time.time() - dt,3)
		# Save experimental results
		with open(os.path.join(EXPERIMENT_FOLDER, str(i), 'results.json'), 'w') as f:
			f.write(json.dumps({
				'date': str(today),
				'args': experiment_args,
				'legends': {
					'short': short_legend,
					'full': full_legend,
					'latex': latex_legend
				},
				'metrics': {
					'ACC': ACC,
					'AUC': AUC,
					'NLL': NLL,
					'RMSE': RMSE
				},
				'elapsed_time': elapsed_time
			}, indent=4))

if options.grid_search:
	list_of_hp = []
	list_of_mean_metrics = []
	for hp in dict_of_auc.keys():
		list_of_hp.append(hp)
		list_of_mean_metrics.append(np.mean(dict_of_auc[hp]))
	optimal_hp = list_of_hp[np.argmax(list_of_mean_metrics)]
	print("Optimal set of HP found: {}".format(optimal_hp))
	print("Overall AUC : {}".format(np.around(np.mean(dict_of_auc[optimal_hp]),3)))
	print("Overall RMSE : {}".format(np.around(np.mean(dict_of_rmse[optimal_hp]),3)))
	print("Overall NLL : {}".format(np.around(np.mean(dict_of_nll[optimal_hp]),3)))

	for i in range(len(list_of_elapsed_times)):
		with open(os.path.join(EXPERIMENT_FOLDER, str(i), 'results.json'), 'w') as f:
			f.write(json.dumps({
				'date': str(today),
				'args': experiment_args,
				'legends': {
					'short': short_legend,
					'full': full_legend,
					'latex': latex_legend
				},
				'metrics': {
					'ACC': dict_of_acc[optimal_hp][i],
					'AUC': dict_of_auc[optimal_hp][i],
					'NLL': dict_of_nll[optimal_hp][i],
					'RMSE': dict_of_rmse[optimal_hp][i]
				},
				'elapsed_time': list_of_elapsed_times[i],
				'optimal_hp': optimal_hp
			}, indent=4))
