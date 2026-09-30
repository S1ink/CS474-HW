from sklearn.svm import SVC


def svm_with_diff_c(train_label, train_data, test_label, test_data):
    '''
    Use different value of cost c to train a svm model. Then apply the trained model
    on testing label and data.
    
    The value of cost c you need to try is listing as follow:
    c = [0.01, 0.1, 1, 2, 3, 5]
    Please set kernel to 'linear' and keep other parameter options as default.
    No return value is needed
    '''

    ### YOUR CODE HERE

    for C in [0.01, 0.1, 1, 2, 3, 5]:
        clf = SVC(kernel='linear', C=C)
        clf.fit(train_data, train_label)
        pred = clf.predict(test_data)
        correct = (pred == test_label)
        print(f"C={C} -> {correct.sum() / correct.size}")

    ### END YOUR CODE
    

def svm_with_diff_kernel(train_label, train_data, test_label, test_data):
    '''
    Use different kernel to train a svm model. Then apply the trained model
    on testing label and data.
    
    The kernel you need to try is listing as follow:
    'linear': linear kernel
    'poly': polynomial kernel
    'rbf': radial basis function kernel
    Please keep other parameter options as default.
    No return value is needed
    '''

    ### YOUR CODE HERE

    for K in ['linear', 'poly', 'rbf']:
        for C in [0.01, 0.1, 1, 2, 3, 5]:
            clf = SVC(kernel=K, C=C)
            clf.fit(train_data, train_label)
            pred = clf.predict(test_data)
            correct = (pred == test_label)
            print(f"K={K}, C={C} -> {correct.sum() / correct.size}")

    ### END YOUR CODE
