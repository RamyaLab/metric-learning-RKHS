python run_tatli_experiment_v1.py -m project_name=food100_img2vec_v1 kernel_params.sigma=1 kernel_type=gaussian loss_type=logistic,hinge
python run_tatli_experiment_v1.py -m project_name=food100_img2vec_v1 kernel_params.degree=2 kernel_type=poly loss_type=logistic
python run_tatli_experiment_v1.py -m project_name=food100_img2vec_v1 kernel_params.degree=4 kernel_type=poly loss_type=hinge
python run_tatli_experiment_v1.py -m project_name=food100_img2vec_v1 kernel_params.alpha=0.5 kernel_type=laplacian loss_type=logistic,hinge
python run_tatli_experiment_v1.py -m project_name=food100_img2vec_v1 kernel_params.alpha=0.5 kernel_type=sigmoid loss_type=logistic,hinge
python run_tatli_experiment_v1.py -m project_name=food100_img2vec_v1 kernel_type=linear loss_type=logistic,hinge