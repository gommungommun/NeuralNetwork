import argparse
import pathlib

def create_parser():
	parser = argparse.ArgumentParser()
	parser.add_argument('--num-samples-per-epoch', type=int, default=2**14,
						help='input batch size for training')
	parser.add_argument('--batch-size', type=int, default=2**4,
	                    help='input batch size for training')
	parser.add_argument('--batch-size-test', type=int, default=2**9,
						help='input batch size for test')
	parser.add_argument('--epochs', type=int, default=20,
	                    help='number of epochs to train (default: 20)')
	parser.add_argument('--lr', type=float, default=1e-2,
	                    help='learning rate')
	parser.add_argument('--log-interval', type=int, default=2**10,
						help='how many batches to wait before logging training status')
	args = parser.parse_args()

	return args

