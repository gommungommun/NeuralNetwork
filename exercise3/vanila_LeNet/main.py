from create_parser import create_parser
from trainer import Trainer
import matplotlib.pyplot as plt

def draw_plot(values_train, values_test, name):
    ax1=plt.figure(figsize=(15, 12))
    plt.plot(values_train, 'r-', label='train')
    plt.plot(values_test, 'b--', label='test')
    if "loss" in name:
        plt.ylabel("cross-entropy loss")
    elif "accuracy" in name:
        plt.ylabel("accuracy (%)")
    plt.xlabel("epoch")
    ax1.legend()
    plt.savefig(name + '.png')

def main():
    args = create_parser()
    trainer = Trainer(args)
    best_test_acc = 0
    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_time = trainer.train(epoch)
        print("Epoch {0:.0f} Complete \nTrain Set took {1:.1f} seconds: Train Set Avg. Accuracy: {2:.4f}".format(epoch, train_time, train_acc))
        test_loss, test_acc, test_time = trainer.test(epoch)
        print('Test Set took {0:.1f} seconds: Test Set Avg. Accuracy: {1:.4f}'.format(test_time, test_acc))
        is_new_best = test_acc > best_test_acc
        if is_new_best:
            trainer.save_model(epoch)
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc*100)
        test_accs.append(test_acc*100)
        draw_plot(train_losses, test_losses, 'plot_loss_origin')
        draw_plot(train_accs, test_accs, 'plot_accuracy_origin')

if __name__ == '__main__':
    main()
