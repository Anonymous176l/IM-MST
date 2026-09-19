import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import time
from utils.utils import *
from model.Transformer import TransformerVar
from model.loss_functions import *
from data_factory.data_loader import get_loader_segment
import logging
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import accuracy_score
os.environ["CUDA_VISIBLE_DEVICES"] = '0, 1, 2, 3'
def adjust_learning_rate(optimizer, epoch, lr_):

    lr_adjust = {epoch: lr_ * (0.5 ** ((epoch - 1) // 1))}

    if epoch in lr_adjust.keys():

        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))

class TwoEarlyStopping:
    def __init__(self, patience=10, verbose=False, dataset_name='', delta=0, type=None):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.best_score2 = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.val_loss2_min = np.inf
        self.delta = delta
        self.dataset = dataset_name

    def __call__(self, val_loss, val_loss2, model, path):

        score = -val_loss
        score2 = -val_loss2

        if self.best_score is None:
            self.best_score = score
            self.best_score2 = score2
            self.save_checkpoint(val_loss, val_loss2, model, path)

        elif score < self.best_score + self.delta or score2 < self.best_score2 + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

        else:
            self.best_score = score
            self.best_score2 = score2
            self.save_checkpoint(val_loss, val_loss2, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, val_loss2, model, path):

        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')

        torch.save(model.state_dict(), os.path.join(path, str(self.dataset) + '_mtc.pth'))

        self.val_loss_min = val_loss
        self.val_loss2_min = val_loss2

class OneEarlyStopping:

    def __init__(self, patience=10, verbose=False, dataset_name='', delta=0, type=None):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.dataset = dataset_name
        self.type = type

    def __call__(self, val_loss, model, path):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)

        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')

        torch.save(model.state_dict(), os.path.join(path, str(self.dataset) + f'_mtc_{self.type}.pth'))
        self.val_loss_min = val_loss

class Solver(object):
    DEFAULTS = {}

    def __init__(self, config):
        self.__dict__.update(Solver.DEFAULTS, **config)

        self.enable_transition = getattr(self, 'enable_transition', False)
        self.transition_weight = getattr(self, 'transition_weight', 0.0)
        self.mtc_branch_weight = float(getattr(self, 'mtc_branch_weight', 0.0))
        self.mtc_context_size = int(getattr(self, 'mtc_context_size', 11))
        self.mtc_inter_layers = int(getattr(self, 'mtc_inter_layers', 1))
        self.mtc_temperature = float(getattr(self, 'mtc_temperature', 0.1))
        self.mtc_transition_weight = float(getattr(self, 'mtc_transition_weight', 0.001))
        self.mtc_freeze_copied_backbone = bool(getattr(self, 'mtc_freeze_copied_backbone', False))
        self.mtc_freeze_base = bool(
            getattr(self, 'mtc_freeze_base', False) and getattr(self, 'mode', None) == 'train'
        )
        if (self.mtc_branch_weight > 0 and bool(getattr(self, 'pretrained_model', None))
                and getattr(self, 'mode', None) == 'train'):
            self.mtc_freeze_base = True
        if self.mtc_branch_weight < 0:
            raise ValueError("mtc_branch_weight must be non-negative")
        loader_mtc_context = self.mtc_context_size if self.mtc_branch_weight > 0 else 0

        self.train_loader, self.vali_loader, self.k_loader = get_loader_segment(self.data_path,
                                                                                batch_size=self.batch_size,
                                                                                patch_size=self.patch_size,
                                                                                mode='train',
                                                                                dataset=self.dataset,
                                                                                mtc_context_size=loader_mtc_context)

        self.test_loader, _ = get_loader_segment(self.data_path, batch_size=self.batch_size, patch_size=self.patch_size,
                                                 mode='test',
                                                 dataset=self.dataset,
                                                 mtc_context_size=loader_mtc_context,
                                                 verbose=False)

        self.thre_loader = self.vali_loader

        if self.memory_initial == "False":
            self.memory_initial = False
        else:
            self.memory_initial = True

        self.memory_init_embedding = None

        requested_device = str(getattr(self, 'device', 'cuda:0'))
        if requested_device == 'auto':
            requested_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        if requested_device.startswith('cuda') and not torch.cuda.is_available():
            print(f'[Device] CUDA is unavailable; falling back from {requested_device} to cpu')
            requested_device = 'cpu'
        self.device = torch.device(requested_device)

        self.build_model(memory_init_embedding=self.memory_init_embedding)

        if getattr(self, 'pretrained_model', None) and getattr(self, 'mode', None) == 'train':
            if not os.path.exists(self.pretrained_model):
                raise FileNotFoundError(f"pretrained_model not found: {self.pretrained_model}")
            self.load_model_state(self.pretrained_model)
            print(f"[MTC] loaded initialization checkpoint: {self.pretrained_model}")

        self.entropy_loss = EntropyLoss()

        self.criterion = nn.MSELoss()

        if self.enable_transition:
            self.transition_loss_fn = TransitionLoss()

        self.logger = logging.getLogger()

        self.logger.setLevel(logging.INFO)

        formatter = logging.Formatter('%(asctime)s - %(message)s')

        stream_handler = logging.StreamHandler()

        stream_handler.setFormatter(formatter)

        self.logger.addHandler(stream_handler)

    def build_model(self, memory_init_embedding):
        self.model = TransformerVar(patch_size=self.patch_size, enc_in=self.input_c, c_out=self.output_c, \
                                    e_layers=3, d_model=self.d_model, n_memory=self.n_memory, device=self.device, \
                                    memory_initial=self.memory_initial, memory_init_embedding=memory_init_embedding,
                                    phase_type=self.phase_type, dataset_name=self.dataset,enable_transition=self.enable_transition,
                                    mtc_branch_weight=self.mtc_branch_weight,
                                    mtc_inter_layers=self.mtc_inter_layers,
                                    mtc_temperature=self.mtc_temperature,
                                    mtc_freeze_copied_backbone=self.mtc_freeze_copied_backbone,
                                    mtc_freeze_base=self.mtc_freeze_base)
        trainable_parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.Adam(trainable_parameters, lr=self.lr)

        if torch.cuda.is_available():
            self.model = torch.nn.DataParallel(self.model, device_ids=[0], output_device=0).to(self.device)

    def prepare_model_input(self, batch_input):
        if isinstance(batch_input, dict):
            model_input = {}
            for key, value in batch_input.items():
                if torch.is_tensor(value):
                    if key == 'target_position':
                        model_input[key] = value.to(self.device, dtype=torch.long)
                    else:
                        model_input[key] = value.float().to(self.device)
                else:
                    model_input[key] = value
            return model_input, model_input['target']

        target = batch_input.float().to(self.device)
        return target, target

    def compute_mtc_score(self, target, output_dict, criterion, gathering_loss_fn):
        output, queries, mem_items = output_dict['out'], output_dict['queries'], output_dict['mem']
        rec_loss = torch.mean(criterion(target, output), dim=-1)
        latent_dist = gathering_loss_fn(queries, mem_items)
        latent_score = torch.softmax(latent_dist / self.temperature, dim=-1)
        score = latent_score * rec_loss

        if self.mtc_branch_weight > 0:
            mtc_output = output_dict.get('mtc')
            if mtc_output is None:
                raise RuntimeError("MTC is enabled but the model did not return MTC outputs")
            mtc_rec = torch.mean(criterion(target, mtc_output['out']), dim=-1)
            transition = mtc_output['transition_score'].unsqueeze(-1).expand_as(mtc_rec)
            mtc_score = mtc_rec + self.mtc_transition_weight * transition
            score = score + self.mtc_branch_weight * mtc_score
        return score

    def compute_mtc_training_loss(self, target, output_dict):
        if self.mtc_branch_weight <= 0:
            return target.new_zeros(())
        mtc_output = output_dict.get('mtc')
        if mtc_output is None:
            raise RuntimeError("MTC is enabled but the model did not return MTC outputs")
        reconstruction = self.criterion(mtc_output['out'], target)
        transition = mtc_output['transition_score_sequence'].mean()
        return reconstruction + self.mtc_transition_weight * transition

    def load_model_state(self, state_or_path):
        if isinstance(state_or_path, (str, os.PathLike)):
            state = torch.load(state_or_path, map_location=self.device)
        else:
            state = state_or_path

        model_is_parallel = isinstance(self.model, nn.DataParallel)
        state_has_parallel_prefix = bool(state) and all(key.startswith('module.') for key in state.keys())
        if model_is_parallel and not state_has_parallel_prefix:
            state = {f'module.{key}': value for key, value in state.items()}
        elif not model_is_parallel and state_has_parallel_prefix:
            state = {key[len('module.'):]: value for key, value in state.items()}

        base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        expects_mtc = getattr(base_model, 'mtc_branch', None) is not None
        checkpoint_has_mtc = any('mtc_branch.' in key for key in state.keys())
        strict = expects_mtc == checkpoint_has_mtc
        incompatible = self.model.load_state_dict(state, strict=strict)

        if expects_mtc:
            base_memory_path = os.path.join('memory_item', f'{self.dataset}_memory_item.pth')
            base_mem = getattr(base_model.mem_module, 'mem', None)
            if not isinstance(base_mem, nn.Parameter) and os.path.exists(base_memory_path):
                restored_mem = torch.load(base_memory_path, map_location=self.device)
                if tuple(restored_mem.shape) == tuple(base_mem.shape):
                    base_model.mem_module.mem = restored_mem.to(self.device)

        if expects_mtc and not checkpoint_has_mtc:
            base_model.initialize_mtc_from_base()
            print('[MTC] initialized independent embedding/encoder/decoder from base checkpoint')
        return incompatible

    def vali(self, vali_loader):
        self.model.eval()

        valid_loss_list = []
        valid_re_loss_list = []
        valid_entropy_loss_list = []
        valid_trans_loss_list = []

        with torch.no_grad():
            for i, (input_data, _) in enumerate(vali_loader):

                model_input, input = self.prepare_model_input(input_data)

                output_dict = self.model(model_input)

                output, queries, mem_items, attn = output_dict['out'], output_dict['queries'], output_dict['mem'], output_dict['attn']

                trans_matrix = output_dict.get('trans_matrix', None)

                rec_loss = self.criterion(output, input)
                entropy_loss = self.entropy_loss(attn)

                loss_trans = torch.tensor(0.0, device=self.device)
                if self.enable_transition and trans_matrix is not None:
                    loss_trans = self.transition_loss_fn(attn, trans_matrix)

                base_loss = rec_loss + self.lambd * entropy_loss + self.transition_weight * loss_trans
                mtc_loss = self.compute_mtc_training_loss(input, output_dict)
                loss = base_loss + self.mtc_branch_weight * mtc_loss

                valid_re_loss_list.append(rec_loss.detach().cpu().numpy())
                valid_entropy_loss_list.append(entropy_loss.detach().cpu().numpy())
                selection_loss = mtc_loss if self.mtc_freeze_base else base_loss
                valid_loss_list.append(selection_loss.detach().cpu().numpy())
                valid_trans_loss_list.append(loss_trans.detach().cpu().numpy())

                del output, queries, mem_items, attn, rec_loss, entropy_loss, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return np.average(valid_loss_list), np.average(valid_re_loss_list), np.average(valid_entropy_loss_list),np.average(valid_trans_loss_list)

    def train(self, training_type):
        print("======================TRAIN MODE======================")

        time_now = time.time()

        path = self.model_save_path

        if not os.path.exists(path):
            os.makedirs(path)
        early_stopping = OneEarlyStopping(patience=10, verbose=True, dataset_name=self.dataset, type=training_type)

        train_steps = len(self.train_loader)

        from tqdm import tqdm

        for epoch in tqdm(range(self.num_epochs)):
            iter_count = 0
            loss_list = []
            rec_loss_list = []
            entropy_loss_list = []
            trans_loss_list = []
            epoch_time = time.time()

            self.model.train()

            for i, (input_data, labels) in enumerate(self.train_loader):

                self.optimizer.zero_grad()

                iter_count += 1
                model_input, input = self.prepare_model_input(input_data)
                output_dict = self.model(model_input)

                output, memory_item_embedding, queries, mem_items, attn = output_dict['out'], output_dict['memory_item_embedding'], output_dict['queries'], output_dict["mem"], output_dict['attn']
                trans_matrix = output_dict.get('trans_matrix', None)

                rec_loss = self.criterion(output, input)
                entropy_loss = self.entropy_loss(attn)
                loss_trans = torch.tensor(0.0, device=self.device)
                if self.enable_transition and trans_matrix is not None:
                    loss_trans = self.transition_loss_fn(attn, trans_matrix)

                base_loss = rec_loss + self.lambd * entropy_loss + self.transition_weight * loss_trans
                mtc_loss = self.compute_mtc_training_loss(input, output_dict)
                loss = base_loss + self.mtc_branch_weight * mtc_loss

                loss_list.append(loss.detach().cpu().numpy())
                entropy_loss_list.append(entropy_loss.detach().cpu().numpy())
                rec_loss_list.append(rec_loss.detach().cpu().numpy())
                trans_loss_list.append(loss_trans.detach().cpu().numpy())

                del output, queries, mem_items, attn
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if (i + 1) % 100 == 0:
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.num_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                try:
                    loss.mean().backward()

                except:
                    import pdb;
                    pdb.set_trace()
                self.optimizer.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))

            train_loss = np.average(loss_list)
            train_entropy_loss = np.average(entropy_loss_list)
            train_rec_loss = np.average(rec_loss_list)
            train_trans_loss = np.average(trans_loss_list)
            valid_loss, valid_re_loss_list, valid_entropy_loss_list,valid_trans_loss_list = self.vali(self.vali_loader)

            print(
                "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
                    epoch + 1, train_steps, train_loss, valid_loss))
            print(
                "Epoch: {0}, Steps: {1} | VALID reconstruction Loss: {2:.7f} Entropy loss Loss: {3:.7f} Trans loss: {4:.7f} ".format(
                    epoch + 1, train_steps, valid_re_loss_list, valid_entropy_loss_list,valid_trans_loss_list))
            print(
                "Epoch: {0}, Steps: {1} | TRAIN reconstruction Loss: {2:.7f} Entropy loss Loss: {3:.7f} Trans loss: {4:.7f} ".format(
                    epoch + 1, train_steps, train_rec_loss, train_entropy_loss,train_trans_loss))

            if torch.cuda.is_available():
                try:
                    free_mem, total_mem = torch.cuda.mem_get_info()
                except AttributeError:
                    current_device = torch.cuda.current_device()
                    total_mem = torch.cuda.get_device_properties(current_device).total_memory
                    reserved_mem = torch.cuda.memory_reserved(current_device)
                    free_mem = total_mem - reserved_mem
                free_gb = free_mem / (1024 ** 3)
                total_gb = total_mem / (1024 ** 3)
                print(f"剩余可用CUDA显存: {free_gb:.2f}GB / {total_gb:.2f}GB")

            early_stopping(valid_loss, self.model, path)

            if early_stopping.early_stop:
                print("Early stopping")
                if torch.cuda.is_available():
                    try:
                        free_mem, total_mem = torch.cuda.mem_get_info()
                    except AttributeError:
                        current_device = torch.cuda.current_device()
                        total_mem = torch.cuda.get_device_properties(current_device).total_memory
                        reserved_mem = torch.cuda.memory_reserved(current_device)
                        free_mem = total_mem - reserved_mem
                    free_gb = free_mem / (1024 ** 3)
                    total_gb = total_mem / (1024 ** 3)
                    print(f"早停时剩余可用CUDA显存: {free_gb:.2f}GB / {total_gb:.2f}GB")
                break

        return memory_item_embedding

    def test(self):
        self.load_model_state(
            os.path.join(str(self.model_save_path), str(self.dataset) + '_mtc_second_train.pth'))
        self.model.eval()

        print("======================TEST MODE======================")

        criterion = nn.MSELoss(reduce=False)
        gathering_loss = GatheringLoss(reduce=False)
        temperature = self.temperature

        train_attens_energy = []
        for i, (input_data, labels) in enumerate(self.train_loader):
            model_input, input = self.prepare_model_input(input_data)
            output_dict = self.model(model_input)
            output, queries, mem_items = output_dict['out'], output_dict['queries'], output_dict['mem']
            rec_loss = torch.mean(criterion(input, output), dim=-1)
            loss = self.compute_mtc_score(input, output_dict, criterion, gathering_loss)
            cri = loss.detach().cpu().numpy()
            train_attens_energy.append(cri)

        train_attens_energy = np.concatenate(train_attens_energy, axis=0).reshape(-1)
        train_energy = np.array(train_attens_energy)

        valid_attens_energy = []
        for i, (input_data, labels) in enumerate(self.thre_loader):
            model_input, input = self.prepare_model_input(input_data)
            output_dict = self.model(model_input)
            output, queries, mem_items = output_dict['out'], output_dict['queries'], output_dict['mem']

            rec_loss = torch.mean(criterion(input, output), dim=-1)
            loss = self.compute_mtc_score(input, output_dict, criterion, gathering_loss)

            cri = loss.detach().cpu().numpy()
            valid_attens_energy.append(cri)
        valid_attens_energy = np.concatenate(valid_attens_energy, axis=0).reshape(-1)
        valid_energy = np.array(valid_attens_energy)
        combined_energy = np.concatenate([train_energy, valid_energy], axis=0)

        thresh = np.percentile(combined_energy, 100 - self.anormly_ratio)
        print("Threshold :", thresh)

        distance_with_q = []
        reconstructed_output = []
        original_output = []
        rec_loss_list = []

        test_labels = []
        test_attens_energy = []
        for i, (input_data, labels) in enumerate(self.test_loader):
            model_input, input = self.prepare_model_input(input_data)
            output_dict = self.model(model_input)
            output, queries, mem_items = output_dict['out'], output_dict['queries'], output_dict['mem']

            rec_loss = torch.mean(criterion(input, output), dim=-1)
            loss = self.compute_mtc_score(input, output_dict, criterion, gathering_loss)

            cri = loss.detach().cpu().numpy()
            test_attens_energy.append(cri)
            test_labels.append(labels)

            d_q = gathering_loss(queries, mem_items) * rec_loss
            distance_with_q.append(d_q.detach().cpu().numpy())
            distance_with_q.append(gathering_loss(queries, mem_items).detach().cpu().numpy())

            reconstructed_output.append(output.detach().cpu().numpy())
            original_output.append(input.detach().cpu().numpy())
            rec_loss_list.append(rec_loss.detach().cpu().numpy())

        test_attens_energy = np.concatenate(test_attens_energy, axis=0).reshape(-1)
        test_labels = np.concatenate(test_labels, axis=0).reshape(-1)
        test_energy = np.array(test_attens_energy)
        test_labels = np.array(test_labels)

        reconstructed_output = np.concatenate(reconstructed_output, axis=0).reshape(-1)
        original_output = np.concatenate(original_output, axis=0).reshape(-1)

        rec_loss_list = np.concatenate(rec_loss_list, axis=0).reshape(-1)

        distance_with_q = np.concatenate(distance_with_q, axis=0).reshape(-1)
        normal_dist = []
        abnormal_dist = []
        for i, l in enumerate(test_labels):
            if l == 0:
                normal_dist.append(distance_with_q[i])
            else:
                abnormal_dist.append(distance_with_q[i])

        pred = (test_energy > thresh).astype(int)
        gt = test_labels.astype(int)

        print("pred:   ", pred.shape)
        print("gt:     ", gt.shape)

        anomaly_state = False
        for i in range(len(gt)):
            if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
                anomaly_state = True
                for j in range(i, 0, -1):
                    if gt[j] == 0:
                        break
                    else:
                        if pred[j] == 0:
                            pred[j] = 1
                for j in range(i, len(gt)):
                    if gt[j] == 0:
                        break
                    else:
                        if pred[j] == 0:
                            pred[j] = 1
            elif gt[i] == 0:
                anomaly_state = False
            if anomaly_state:
                pred[i] = 1

        pred = np.array(pred)
        gt = np.array(gt)
        print("pred: ", pred.shape)
        print("gt:   ", gt.shape)

        accuracy = accuracy_score(gt, pred)
        precision, recall, f_score, support = precision_recall_fscore_support(gt, pred,
                                                                              average='binary')
        print(
            "Accuracy : {:0.4f}, Precision : {:0.4f}, Recall : {:0.4f}, F-score : {:0.4f} ".format(accuracy, precision,
                                                                                                   recall, f_score))
        print('=' * 50)

        self.logger.info(f"Dataset: {self.dataset}")
        self.logger.info(f"number of items: {self.n_memory}")
        self.logger.info(f"Precision: {round(precision, 4)}")
        self.logger.info(f"Recall: {round(recall, 4)}")
        self.logger.info(f"f1_score: {round(f_score, 4)} \n")

        return accuracy, precision, recall, f_score

    def get_memory_initial_embedding(self, training_type='second_train'):

        self.load_model_state(
            os.path.join(str(self.model_save_path), str(self.dataset) + '_mtc_first_train.pth'))
        self.model.eval()

        for i, (input_data, labels) in enumerate(self.k_loader):

            model_input, input = self.prepare_model_input(input_data)
            if i == 0:
                output = self.model(model_input)['queries']
            else:
                output = torch.cat([output, self.model(model_input)['queries']], dim=0)

        self.memory_init_embedding = k_means_clustering(x=output, n_mem=self.n_memory, d_model=self.d_model)

        self.memory_initial = False

        self.build_model(memory_init_embedding=self.memory_init_embedding.detach())

        memory_item_embedding = self.train(training_type=training_type)

        memory_item_embedding = memory_item_embedding[:int(self.n_memory), :]

        item_folder_path = "memory_item"
        if not os.path.exists(item_folder_path):
            os.makedirs(item_folder_path)

        item_path = os.path.join(item_folder_path, str(self.dataset) + '_memory_item.pth')

        torch.save(memory_item_embedding, item_path)

    def test_adapt(self):
        """Run selective test-time fine-tuning (STTF)."""
        model_path = os.path.join(str(self.model_save_path),
                                  f"{self.dataset}_mtc_second_train.pth")
        self.load_model_state(model_path)
        self.model.eval()
        print("================== TEST_ADAPT MODE ==================")
        criterion = nn.MSELoss(reduction='none')
        gathering_loss_fn = GatheringLoss(reduce=False)
        temperature = self.temperature

        train_scores = []
        for (input_data, _) in self.train_loader:
            model_input, X = self.prepare_model_input(input_data)
            out_dict = self.model(model_input)
            output, queries, mem_items = out_dict['out'], out_dict['queries'], out_dict['mem']
            score = self.compute_mtc_score(X, out_dict, criterion, gathering_loss_fn)
            train_scores.append(score.detach().cpu().numpy())
        train_scores = np.concatenate(train_scores, axis=0).reshape(-1)

        valid_scores = []
        for (input_data, _) in self.thre_loader:
            model_input, X = self.prepare_model_input(input_data)
            out_dict = self.model(model_input)
            output, queries, mem_items = out_dict['out'], out_dict['queries'], out_dict['mem']
            score = self.compute_mtc_score(X, out_dict, criterion, gathering_loss_fn)
            valid_scores.append(score.detach().cpu().numpy())
        valid_scores = np.concatenate(valid_scores, axis=0).reshape(-1)

        combined = np.concatenate([train_scores, valid_scores], axis=0)
        thresh = np.percentile(combined, 100 - self.anormly_ratio)
        print("Threshold (adaptive test):", thresh)

        base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        adapt_params = []
        adapt_params += list(base_model.embedding.parameters())
        adapt_params += list(base_model.encoder.parameters())
        adapt_params += list(base_model.weak_decoder.parameters())
        if hasattr(base_model, 'memory'):
            adapt_params += list(base_model.memory.parameters())
        elif hasattr(base_model, 'memory_items'):
            adapt_params.append(base_model.memory_items)
        adapt_lr = self.lr if (hasattr(self, "lr") and self.lr > 0) else 1e-5
        adapt_optimizer = torch.optim.SGD(adapt_params, lr=adapt_lr)

        all_scores = []
        all_labels = []

        for i, (input_data, labels) in enumerate(self.test_loader):
            model_input, X = self.prepare_model_input(input_data)
            labels = labels.numpy()
            out_dict = self.model(model_input)
            output, queries, mem_items = out_dict['out'], out_dict['queries'], out_dict['mem']
            rec_loss = torch.mean(criterion(X, output), dim=-1)
            score = self.compute_mtc_score(X, out_dict, criterion, gathering_loss_fn)
            score_np = score.detach().cpu().numpy()
            all_scores.append(score_np.reshape(-1))
            all_labels.append(labels.reshape(-1))
            normal_mask = (score < thresh).float()

            if normal_mask.sum().item() > 0:
                self.model.train()
                old_params = [p.data.clone() for p in adapt_params]
                adapt_iters = 3
                for t in range(adapt_iters):
                    adapt_optimizer.zero_grad()
                    out_dict_t = self.model(X, compute_mtc=False)
                    output_t = out_dict_t['out']
                    queries_t = out_dict_t['queries']
                    mem_items_t = out_dict_t['mem']
                    rec_loss_t = torch.mean(criterion(X, output_t), dim=-1)
                    latent_dist_t = gathering_loss_fn(queries_t, mem_items_t)
                    latent_score_t = torch.softmax(latent_dist_t / temperature, dim=-1)
                    score_t = latent_score_t * rec_loss_t
                    current_mask = normal_mask
                    if current_mask.sum().item() == 0:
                        break
                    adapt_loss = (rec_loss_t * current_mask).sum() / current_mask.sum()
                    adapt_loss.backward()
                    adapt_optimizer.step()
                    psi = 0.2
                    for p, p_old in zip(adapt_params, old_params):
                        p.data = p_old * (1 - psi) + p.data * psi
                    old_params = [p.data.clone() for p in adapt_params]
                self.model.eval()

        all_scores = np.concatenate(all_scores, axis=0).reshape(-1)
        all_labels = np.concatenate(all_labels, axis=0).reshape(-1)
        preds = (all_scores > thresh).astype(int)
        gt = all_labels.astype(int)
        anomaly_state = False
        for i in range(len(gt)):
            if gt[i] == 1 and preds[i] == 1 and not anomaly_state:
                anomaly_state = True
                for j in range(i, -1, -1):
                    if gt[j] == 0:
                        break
                    preds[j] = 1
                for j in range(i, len(gt)):
                    if gt[j] == 0:
                        break
                    preds[j] = 1
            elif gt[i] == 0:
                anomaly_state = False
            if anomaly_state:
                preds[i] = 1
        preds = np.array(preds)
        gt = np.array(gt)
        accuracy = accuracy_score(gt, preds)
        precision, recall, f1_score, _ = precision_recall_fscore_support(gt, preds, average='binary')
        print(f"Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F-score: {f1_score:.4f}")
        self.logger.info(f"Dataset: {self.dataset}")
        self.logger.info(f"number of items: {self.n_memory}")
        self.logger.info(f"Precision: {precision:.4f}")
        self.logger.info(f"Recall: {recall:.4f}")
        self.logger.info(f"f1_score: {f1_score:.4f}\n")
        return accuracy, precision, recall, f1_score
