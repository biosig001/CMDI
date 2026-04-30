import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from scipy.stats import entropy

from .models.DDPM_variants import DiADConditionalDDPMModel
from .models.autoencoder_kl_1d import AutoencoderKL1D
from .utils.frequency_loss import FrequencyCriterion
from .utils.tools import EarlyStopping, linear_amplitude_calibration
from .utils.impute_util import get_multiple_complementary_masks
from ts_benchmark.baselines.utils import anomaly_detection_data_provider
from ts_benchmark.baselines.utils import train_val_split
from ts_benchmark.utils.model_io import ModelIOManager


def get_model_config():
    return {
        "lr": 0.001,
        "seq_len": 192,
        "dropout": 0.1,
        "num_epochs": 10,
        "batch_size": 256,
        "use_pretrain_autoencoder": False,
        "autoencoder_epochs": 20,
        "ae_z_channels": 16,
        "ae_ch": 64,
        "ae_ch_mult": [1, 2, 4],
        "timesteps": 200,
        "beta_schedule": "linear",
        "beta_start": 0.0001,
        "beta_end": 0.02,
        "num_sampling_steps": 50,
        "anomaly_ratio": [0.1, 0.5, 1.0, 2, 3, 5.0, 10.0, 15, 20, 25],
        "revin": 1,
        "affine": 0,
        "subtract_last": 0,
        "inference_patch_size": 16,
        "inference_patch_stride": 8,
        "scale_set": (1, 1, 2, 2, 4),
        "num_mask_cache": 1000,
        "score_return_type": "time_freq_scores",
        "rec_seed": 2025,
    }


class DDPMConfig:
    def __init__(self, **kwargs):
        base_config = get_model_config()
        for key, value in base_config.items():
            setattr(self, key, value)

        for key, value in kwargs.items():
            if key in base_config:
                setattr(self, key, value)

    @property
    def pred_len(self):
        return self.seq_len

    @property
    def learning_rate(self):
        return self.lr
    
    def print_config_summary(self):
        print("=" * 60)
        print("DDPM Settings:")
        print(f"   Timesteps: {self.timesteps}")
        print(f"   Sampling steps: {self.num_sampling_steps}")
        print(f"   Beta schedule: {self.beta_schedule}")
        print("   Noise network: CCDM")
        print("=" * 60)


class CMDI:
    def __init__(self, model_size="medium", **kwargs):
        super(CMDI, self).__init__()
        self.config = DDPMConfig(**kwargs)
        self.scaler = StandardScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.MSELoss()
        self.seq_len = self.config.seq_len
        self.model_name = f"DDPM_only_{model_size.upper()}"
        self.using_pretrain = False
        self.pretrain_model_path = None
        self.pretrain_autoencoder_path = None
        self.num_sampling_steps = self.config.num_sampling_steps
        self.num_steps = self.num_sampling_steps
        self.mask_cache = None
        self.autoencoder = None
        self.latent_seq_len = None
        self.latent_feature_dim = None

        self.config.print_config_summary()
        print(f"🔧 Sampling steps: {self.num_sampling_steps}")
        print(f"💾 Device: {self.device}")
        print(f"📱 Model name: {self.model_name}")
        print()

    def set_pretrain(self, using_pretrain, pretrain_model_path):
        self.using_pretrain = using_pretrain
        use_ushape = True
        id_str = f"_{use_ushape}"
        self.pretrain_model_path = pretrain_model_path + id_str + '.pth'
        self.pretrain_autoencoder_path = pretrain_model_path + '_autoencoder.pth'
    
    def _should_sample_latent(self):
        mode = "mean"
        if mode not in ("mean", "sample"):
            mode = "mean"
        return mode == "sample"

    def _encode_latent(self, batch_x, sample_override=None):
        """
        Encode input to latent space with consistent sampling.
        """
        if sample_override is None:
            sample_flag = self._should_sample_latent()
        else:
            sample_flag = sample_override
        return self.autoencoder.encode(batch_x, sample_posterior=sample_flag)
    
    def _precompute_mask_cache(self):
        print(f"🔄 Precomputing mask cache... ({self.config.num_mask_cache} masks)")
        mask_cache = []
        latent_seq_len = getattr(self.config, 'latent_seq_len', self.config.latent_seq_len)
        latent_c_in = getattr(self.config, 'latent_c_in', self.config.latent_c_in)
        data_shape = (1, latent_seq_len, latent_c_in)
        test_num_masks = 2

        for i in range(self.config.num_mask_cache):
            masks = get_multiple_complementary_masks(
                data_shape,
                num_masks=test_num_masks,
                strategy="multi_scale_block",
                scale_set=self.config.scale_set,
                device="cpu",
                mask_type="missing",
            )
            mask_count = len(masks)
            if mask_count == 0:
                raise RuntimeError("Generated mask count is 0. Check scale_set or mask config.")
            mask_cache.append(masks[np.random.randint(0, mask_count)].squeeze(0))
        
        self.mask_cache = mask_cache

    
    def _get_random_mask(self):
        import random
        return self.mask_cache[random.randint(0, len(self.mask_cache) - 1)]


    @staticmethod
    def required_hyper_params() -> dict:
        """
        Return the hyperparameters required by model.

        :return: An empty dictionary indicating that model does not require additional hyperparameters.
        """
        return {}

    def __repr__(self) -> str:
        """
        Returns a string representation of the model name.
        """
        return self.model_name

    def detect_hyper_param_tune(self, train_data: pd.DataFrame):
        """
        Automatically tune hyperparameters based on training data characteristics.
        
        :param train_data: Training time series data
        """
        try:
            freq = pd.infer_freq(train_data.index)
        except Exception as ignore:
            freq = 'S'
        if freq == None:
            raise ValueError("Irregular time intervals")
        elif freq[0].lower() not in ["m", "w", "b", "d", "h", "t", "s"]:
            self.config.freq = "s"
        else:
            self.config.freq = freq[0].lower()

        # Set feature dimensions
        column_num = train_data.shape[1]
        self.config.enc_in = column_num
        self.config.dec_in = column_num
        self.config.c_out = column_num
        self.config.c_in = column_num
        self.config.label_len = 48



    def detect_fit(self, train_data: pd.DataFrame, test_data: pd.DataFrame):
        """
        Train the DDPM model for anomaly detection using Denoising Diffusion Probabilistic Models with progress bars.
        Supports two training modes: end-to-end and staged training.

        :param train_data: Time series data used for training
        :param test_data: Time series data for testing (used for validation split)
        """
        print("=" * 50)
        print("🚀 Starting DDPM training for anomaly detection...")
        training_mode = "end_to_end"
        print(f"📋 Training mode: {training_mode}")
        print("=" * 50)
        
        self.detect_hyper_param_tune(train_data)
        setattr(self.config, "task_name", "anomaly_detection")
     
        ddconfig = {
            "double_z": True,
            "z_channels": self.config.ae_z_channels,
            "resolution": self.config.seq_len,
            "in_channels": self.config.c_in,
            "out_ch": self.config.c_in,
            "ch": self.config.ae_ch,
            "ch_mult": self.config.ae_ch_mult,
            "num_res_blocks": 4,
            "attn_resolutions": [48, 96],
            "dropout": self.config.dropout,
            "resamp_with_conv": True,
            
        }
        self.autoencoder = AutoencoderKL1D(
            ddconfig=ddconfig,
            embed_dim=self.config.ae_z_channels,
            use_revin=self.config.revin,
            affine=self.config.affine,
            subtract_last=self.config.subtract_last
        ).to(self.device)
        with torch.no_grad():
            dummy = torch.zeros(1, self.config.seq_len, self.config.c_in, device=self.device)
            z_embed = self._encode_latent(dummy, sample_override=False)
            self.latent_feature_dim = int(z_embed.shape[2])
            self.latent_seq_len = int(z_embed.shape[1])
        print(f"🔧 Latent shape: Lz={self.latent_seq_len}, Dz={self.latent_feature_dim}")
        self.config.latent_c_in = self.latent_feature_dim
        self.config.latent_c_out = self.latent_feature_dim
        self.config.latent_dec_in = self.latent_feature_dim
        self.config.latent_enc_in = self.latent_feature_dim
        self.config.latent_seq_len = self.latent_seq_len
        
        print("Using DiADConditionalDDPMModel")
        self.model = DiADConditionalDDPMModel(self.config).to(self.device)


        print("📊 Preprocessing data...")
        train_data_value, valid_data = train_val_split(train_data, 0.8, None)
        self.scaler.fit(train_data_value.values)

        train_data_value = pd.DataFrame(
            self.scaler.transform(train_data_value.values),#self.scaler.transform()
            columns=train_data_value.columns,
            index=train_data_value.index,
        )

        valid_data = pd.DataFrame(
            self.scaler.transform(valid_data.values),#self.scaler.transform()
            columns=valid_data.columns,
            index=valid_data.index,
        )


        self.valid_data_loader = anomaly_detection_data_provider(
            valid_data,
            batch_size=self.config.batch_size,
            win_size=self.config.seq_len,
            step=1,
            mode="val"
        )

        self.train_data_loader = anomaly_detection_data_provider(
            train_data_value,
            batch_size=self.config.batch_size,
            win_size=self.config.seq_len,
            step=1,
            mode="train"
        )
        
        self._precompute_mask_cache()



        
        if self.using_pretrain and os.path.exists(self.pretrain_model_path):
            print("🔄 Loading pretrained model...")
 
            return

        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"📈 Total parameters: {total_params:,}")
        print(f"💾 Device: {self.device}")
        print(f"🔧 Batch size: {self.config.batch_size}")
        print("🚀 Using end-to-end training (AE pretrain + latent DDPM)")
        self._train_end_to_end()



        print("\n" + "=" * 50)
        print("🎉 Training complete!")
        print("=" * 50)
    

    
    def _set_deterministic_reconstruction(self):
        """
        Set deterministic settings for reconstruction.
        """
        seed = self.config.rec_seed  
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        
        original_deterministic = torch.backends.cudnn.deterministic
        original_benchmark = torch.backends.cudnn.benchmark
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        return original_deterministic, original_benchmark
    
    def _restore_cudnn_settings(self, original_deterministic, original_benchmark):
        """
        Restore original cuDNN settings.
        """
        torch.backends.cudnn.deterministic = original_deterministic
        torch.backends.cudnn.benchmark = original_benchmark
        



    def _validate_autoencoder_pretraining(self):
        """Validate AutoEncoder pretraining performance."""
        total_loss = []
        self.autoencoder.eval()
        ae_criterion = nn.MSELoss()
        ae_kl_weight = 1e-4
        
        with torch.no_grad():
            for input_data, _ in self.valid_data_loader:
                input_data = input_data.to(self.device)
                
                x_recon, posterior = self.autoencoder(
                    input_data, return_posterior=True, sample_posterior=True
                )
                recon_loss = ae_criterion(x_recon, input_data)
                kl_loss = posterior.kl().mean()
                ae_loss = recon_loss + ae_kl_weight * kl_loss
         
                total_loss.append(ae_loss.detach().cpu().numpy())
        
        total_loss = np.mean(total_loss)
        self.autoencoder.train()
        return total_loss
    

    
    def _train_autoencoder_stage_pretraining(self):
        """Stage 1: train AutoEncoder only."""
        ae_params = list(self.autoencoder.parameters())
        autoencoder_lr = 0.001
        ae_kl_weight = 1e-4
        patience = 5
        ae_optimizer = torch.optim.Adam(ae_params, lr=autoencoder_lr)
        ae_early_stopping = EarlyStopping(patience=patience, pretrain_model_path=self.pretrain_autoencoder_path, verbose=True)
        ae_criterion = nn.MSELoss()
        print(f"🎯 AutoEncoder pretraining starts, total {self.config.autoencoder_epochs} epochs...")
        epoch_pbar = tqdm(range(self.config.autoencoder_epochs), desc="AutoEncoder pretraining", ncols=100)
        
        for epoch in epoch_pbar:
            epoch_time = time.time()
            train_loss = []
            self.autoencoder.train()
            
            batch_pbar = tqdm(self.train_data_loader, 
                            desc=f"AE pretrain Epoch {epoch+1}/{self.config.autoencoder_epochs}", 
                            leave=False, ncols=100)
            
            for i, (batch_x, batch_y) in enumerate(batch_pbar):
                ae_optimizer.zero_grad()
                
                batch_x = batch_x.float().to(self.device)
                
                x_recon, posterior = self.autoencoder(
                    batch_x, return_posterior=True, sample_posterior=True
                )
                recon_loss = ae_criterion(x_recon, batch_x)
                kl_loss = posterior.kl().mean()
                ae_loss = recon_loss + ae_kl_weight * kl_loss
                
                
                train_loss.append(ae_loss.item())
                
                if i % 10 == 0:
                    batch_pbar.set_postfix({
                        'ae_loss': f'{ae_loss.item():.6f}',
                        'recon': f'{recon_loss.item():.6f}',
                        'kl': f'{kl_loss.item():.6f}'
                    })
                
                ae_loss.backward()
                ae_optimizer.step()
            
            epoch_cost_time = time.time() - epoch_time
            train_loss = np.average(train_loss)
            
            valid_loss = self._validate_autoencoder_pretraining()
            
            epoch_pbar.set_postfix({
                'Train Loss': f'{train_loss:.6f}',
                'Valid Loss': f'{valid_loss:.6f}',
                'Time': f'{epoch_cost_time:.1f}s'
            })
            
            print(f"✅ AE pretrain Epoch {epoch + 1}/{self.config.autoencoder_epochs} complete - "
                  f"train loss: {train_loss:.6f}, valid loss: {valid_loss:.6f}, "
                  f"time: {epoch_cost_time:.2f}s")
            
            ae_early_stopping(valid_loss, self.autoencoder)
            if ae_early_stopping.early_stop:
                print(f"⏰ AutoEncoder early stopping triggered at epoch {epoch + 1}")
                break
        
        print("✅ AutoEncoder pretraining complete!")

        for param in self.model.parameters():
            param.requires_grad = True
    


    
    def _train_end_to_end(self):
        """End-to-end training: AE pretrain then latent DDPM."""
        print("🚀 Using end-to-end training (AE pretrain + latent DDPM)...")
        if self.config.use_pretrain_autoencoder:
            model_io = ModelIOManager()
            self.autoencoder = model_io.load_model(self.autoencoder, self.pretrain_autoencoder_path, self.device)
        else:
            self._train_autoencoder_stage_pretraining()
        self.autoencoder.eval()
        
        print("🚀 Starting latent DDPM training...")
        patience = 5
        self.early_stopping = EarlyStopping(patience=patience, pretrain_model_path=self.pretrain_model_path, verbose=True)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr)
        
        epoch_pbar = tqdm(range(self.config.num_epochs), desc="Latent DDPM training", ncols=100)
        for epoch in epoch_pbar:
            epoch_time = time.time()
            train_loss = []
            self.model.train()
            
            batch_pbar = tqdm(self.train_data_loader, desc=f"DDPM Epoch {epoch+1}/{self.config.num_epochs}", leave=False, ncols=100)
            for i, (batch_x, batch_y) in enumerate(batch_pbar):
                self.optimizer.zero_grad()
                batch_x = batch_x.float().to(self.device, non_blocking=True)
                
                mask = self._get_random_mask()
                mask = mask.unsqueeze(0).repeat(batch_x.size(0), 1, 1).float().to(self.device)
                
                with torch.no_grad():
                    z = self._encode_latent(batch_x)
                
                ddpm_loss, recon_loss = self.model.compute_loss(z, mask)
                recon_weight = 0.1
                total_loss = ddpm_loss + recon_weight * recon_loss
                total_loss.backward()
                self.optimizer.step()
                
                if i % 2 == 0:
                    batch_pbar.set_postfix({'ddpm_loss': f'{ddpm_loss.item():.6f}', 'recon_loss': f'{recon_loss.item():.6f}', 'total_loss': f'{total_loss.item():.6f}'})
                train_loss.append(total_loss.item())
            
            epoch_cost_time = time.time() - epoch_time
            train_loss = np.average(train_loss)
            valid_loss = self.detect_validate(self.valid_data_loader)
            epoch_pbar.set_postfix({'Train Loss': f'{train_loss:.6f}', 'Valid Loss': f'{valid_loss:.6f}', 'Time': f'{epoch_cost_time:.1f}s'})
            print(f"✅ DDPM Epoch {epoch + 1}/{self.config.num_epochs} complete - train loss: {train_loss:.6f}, valid loss: {valid_loss:.6f}, time: {epoch_cost_time:.2f}s")
            self.early_stopping(valid_loss, self.model)
            if self.early_stopping.early_stop:
                print(f"⏰ Early stopping triggered at epoch {epoch + 1}")
                break
        print("✅ End-to-end training complete!")

    def detect_validate(self, valid_data_loader):
        """
        Validate DDPM loss in latent space.
        """
        total_loss = []
        self.model.eval()
        recon_weight = 0.1

        with torch.no_grad():
            valid_pbar = tqdm(valid_data_loader, desc="Validating", leave=False, ncols=100)
            for input_data, _ in valid_pbar:
                input_data = input_data.to(self.device)
                mask = self._get_random_mask()
                mask = mask.unsqueeze(0).repeat(input_data.size(0), 1, 1).float().to(self.device)
                z = self._encode_latent(input_data)
               
                ddpm_loss, recon_loss = self.model.compute_loss(z, mask)
                total_loss_value = ddpm_loss + recon_weight * recon_loss
                total_loss.append(total_loss_value.detach().cpu().numpy())

        total_loss = np.mean(total_loss)
        self.model.train()
        return total_loss 
 
 

    def detect_score(self, test: pd.DataFrame) -> tuple:
        """
        Detect anomaly scores using REFlow model with temp and freq scores.
        
        :param test: Test data
        :return: Tuple of (anomaly scores, auxiliary scores)
        """
        print("🔍 Starting anomaly score computation...")
        
        test = pd.DataFrame(
            self.scaler.transform(test.values), columns=test.columns, index=test.index
        )
        
        model_io = ModelIOManager()
        self.model = model_io.load_model(self.model, self.pretrain_model_path, self.device)
        self.autoencoder = model_io.load_model(self.autoencoder, self.pretrain_autoencoder_path, self.device)
        self.autoencoder.eval()
        if self.model is None:
            raise ValueError("Model not trained. Call the fit() function first.")

        config = self.config

        self.thre_loader = anomaly_detection_data_provider(
            test,
            batch_size=config.batch_size,
            win_size=config.seq_len,
            step=1,
            mode="thre",
        )

        self.model.to(self.device)
        self.model.eval()
        
        self.temp_anomaly_criterion = nn.MSELoss(reduce=False)
        self.freq_anomaly_criterion = FrequencyCriterion(config)

        print("Sampler: ddpm")
        
        scores_dict = self._compute_anomaly_scores_from_loader(
            self.thre_loader, "Computing anomaly scores", enable_plotting=True
        )
        
        temp_scores = scores_dict['temp_scores']
        time_freq_scores = scores_dict['time_freq_scores']

        score_return_type = getattr(config, 'score_return_type', 'time_freq_scores')
        print(f"🔧 Returning score type: {score_return_type}")
        
        if score_return_type == "temp_scores":
            print("✅ Returning temporal scores")
            return temp_scores, temp_scores
        elif score_return_type == "time_freq_scores":
            print("✅ Returning time-frequency scores")
            return time_freq_scores, time_freq_scores
        else:
            print(f"⚠️ Unknown score return type: {score_return_type}. Defaulting to time_freq_scores.")
            return time_freq_scores, time_freq_scores

    def _compute_anomaly_scores_from_loader(self, data_loader, description="Computing anomaly scores", enable_plotting=False, plot_batch_y=None):
        temp_scores = []
        freq_scores = []
        
        with torch.no_grad():
            score_pbar = tqdm(data_loader, desc=description, ncols=100)
            for i, (batch_x, batch_y) in enumerate(score_pbar):
                batch_x = batch_x.float().to(self.device)
                
                reconstructed = self._impute_with_multiple_masks(batch_x)
                
                temp_score = torch.mean(self.temp_anomaly_criterion(batch_x, reconstructed), dim=-1)
                freq_score = torch.mean(self.freq_anomaly_criterion(reconstructed, batch_x), dim=-1)
                

                temp_scores.append(temp_score.detach().cpu().numpy())
                freq_scores.append(freq_score.detach().cpu().numpy())
        
        temp_scores = np.concatenate(temp_scores, axis=0).reshape(-1)
        freq_scores = np.concatenate(freq_scores, axis=0).reshape(-1)
        
        adaptive_weights = self.calculate_adaptive_weights(temp_scores, freq_scores)
        time_freq_scores = (adaptive_weights['temp_weight'] * temp_scores +
                            adaptive_weights['freq_weight'] * freq_scores)
        
        score_return_type = getattr(self.config, 'score_return_type', 'time_freq_scores')
        if score_return_type == "temp_scores":
            final_scores = temp_scores
        else:
            final_scores = time_freq_scores
        
        return {
            'temp_scores': temp_scores,
            'freq_scores': freq_scores,
            'time_freq_scores': time_freq_scores,
            'final_scores': final_scores
        }

    def detect_label(self, test: pd.DataFrame) -> np.ndarray:
        """
        Detect anomaly labels.

        :param test: Test data
        :return: Anomaly labels and scores
        """
        test = pd.DataFrame(
            self.scaler.transform(test.values), columns=test.columns, index=test.index
        )

        model_io = ModelIOManager()
        self.model = model_io.load_model(self.model, self.pretrain_model_path, self.device)
        self.autoencoder = model_io.load_model(self.autoencoder, self.pretrain_autoencoder_path, self.device)
        if self.model is None:
            raise ValueError("Model not trained. Call the fit() function first.")

        config = self.config

        self.test_data_loader = anomaly_detection_data_provider(
            test,
            batch_size=config.batch_size,
            win_size=config.seq_len,
            step=1,
            mode="test",
        )

        self.thre_loader = anomaly_detection_data_provider(
            test,
            batch_size=config.batch_size,
            win_size=config.seq_len,
            step=1,
            mode="thre",
        )
        
        self.model.to(self.device)
        self.model.eval()
        self.temp_anomaly_criterion = nn.MSELoss(reduce=False)
        self.freq_anomaly_criterion = FrequencyCriterion(config)
        
        print("Sampler: ddpm")



        print("\n\n(3) Computing final test anomaly scores\n\n")
        final_test_scores = self._compute_anomaly_scores_from_loader(
            self.thre_loader, "Computing final test anomaly scores"
        )
        final_test_energy = final_test_scores['final_scores']
        combined_energy = final_test_energy
        if not isinstance(self.config.anomaly_ratio, list):
            self.config.anomaly_ratio = [self.config.anomaly_ratio]

        preds = {}
        for ratio in self.config.anomaly_ratio:
            threshold = np.percentile(combined_energy, 100 - ratio)
            preds[ratio] = (final_test_energy > threshold).astype(int)

        return preds, final_test_energy

        


    def calculate_adaptive_weights(self, temp_score, freq_score, likelihood_score=None):
        """
        Compute adaptive weights from score distributions.
        """
        scores = [temp_score, freq_score]
        score_names = ['temp', 'freq']
        
        if likelihood_score is not None:
            scores.append(likelihood_score)
            score_names.append('likelihood')
        
        weights = {}
        
        entropies = []
        for score in scores:
            hist, _ = np.histogram(score, bins=50, density=True)
            hist = hist + 1e-10
            hist = hist / np.sum(hist)
            score_entropy = entropy(hist)
            entropies.append(score_entropy)
        
        entropy_weights = np.array(entropies) / np.sum(entropies)
        
        distribution_weights = []
        for score in scores:
            cv = np.std(score) / (np.mean(score) + 1e-10)
            skewness = np.mean(((score - np.mean(score)) / (np.std(score) + 1e-10)) ** 3)
            kurtosis = np.mean(((score - np.mean(score)) / (np.std(score) + 1e-10)) ** 4) - 3
            
            distribution_score = cv * (1 + abs(skewness)) * (1 + abs(kurtosis))
            distribution_weights.append(distribution_score)
        
        distribution_weights = np.array(distribution_weights)
        distribution_weights = distribution_weights / np.sum(distribution_weights)
        
        rank_consistency_weights = []
        if len(scores) > 1:
            for i, score in enumerate(scores):
                consistency_sum = 0
                for j, other_score in enumerate(scores):
                    if i != j:
                        from scipy.stats import spearmanr
                        corr, _ = spearmanr(score, other_score)
                        consistency_sum += (1 - abs(corr))
                rank_consistency_weights.append(consistency_sum / (len(scores) - 1))
        else:
            rank_consistency_weights = [1.0]
        
        rank_consistency_weights = np.array(rank_consistency_weights)
        rank_consistency_weights = rank_consistency_weights / np.sum(rank_consistency_weights)
        
        
        final_weights = entropy_weights
        for i, name in enumerate(score_names):
            weights[f'{name}_weight'] = final_weights[i]
        
        print("🔧 Adaptive weight computation complete:")
        print(f"   Temporal weight: {weights.get('temp_weight', 0):.4f}")
        print(f"   Frequency weight: {weights.get('freq_weight', 0):.4f}")
        if likelihood_score is not None:
            print(f"   Likelihood weight: {weights.get('likelihood_weight', 0):.4f}")
        
        return weights

 

    def _impute_with_multiple_masks(self, batch_x):
        device = batch_x.device
        
        original_deterministic, original_benchmark = self._set_deterministic_reconstruction()     
        
        all_reconstructions = []
        
        test_num_masks = 2
        scale_list = list(self.config.scale_set)
        if len(scale_list) == 0:
            raise ValueError("multi_scale_block requires a non-empty scale_set")
        num_iterations = len(scale_list)
        print(f"🔁 Multi-scale imputation enabled: scale_set={scale_list}, iterations={num_iterations}")
        
        for iteration in range(num_iterations):
            with torch.no_grad():
                z_batch = self._encode_latent(batch_x)

                mask_shape = z_batch.shape
            current_block_size = int(scale_list[iteration])
            masks = get_multiple_complementary_masks(
                mask_shape,
                num_masks=test_num_masks,
                strategy="block",
                block_size=current_block_size,
                scale_set=self.config.scale_set,
                device=device,
                mask_type="missing",
            )
            
            total_coverage = torch.zeros_like(masks[0], dtype=torch.bool)
            for i, mask in enumerate(masks):
                total_coverage = total_coverage | mask
                mask_coverage = mask.float().mean().item()
                if iteration == 0:
                    print(f"   Mask {i+1} missing coverage: {mask_coverage:.3f}")
            
            total_missing_coverage = total_coverage.float().mean().item()
            if iteration == 0:
                print(f"   Total missing coverage: {total_missing_coverage:.3f}")
                if total_missing_coverage < 0.99:
                    print(f"   ⚠️ Warning: total missing coverage below 100% ({total_missing_coverage:.3f})")
                else:
                    print("   ✅ Total missing coverage reached 100%")
            
            masks_float = [mask.float() for mask in masks]
            
            imputed_results = []
            for mask in masks_float:
                imputed_z = self.model.impute(z_batch, mask, num_steps=self.num_steps)
                
                imputed_results.append(imputed_z)

            reconstructed_z = torch.zeros_like(z_batch)
            for i, (mask, imputed_z) in enumerate(zip(masks_float, imputed_results)):
                reconstructed_z = reconstructed_z + mask * imputed_z
            with torch.no_grad():
                reconstructed = self.autoencoder.decode(reconstructed_z)

            
            all_reconstructions.append(reconstructed)
                
        self._restore_cudnn_settings(original_deterministic, original_benchmark)
        
        if num_iterations > 1:
            stacked_reconstructions = torch.stack(all_reconstructions, dim=0)  # [K, B, T, C]
            eps = 1e-6
            mean_recon = torch.mean(stacked_reconstructions, dim=0, keepdim=True)
            dev2 = (stacked_reconstructions - mean_recon) ** 2 + eps
            inv_var = 1.0 / dev2
            weights = inv_var / (inv_var.sum(dim=0, keepdim=True) + eps)
            final_reconstructed = (weights * stacked_reconstructions).sum(dim=0)
        else:
            final_reconstructed = all_reconstructions[0]

        q = 0.7
        per_ch = False
        final_reconstructed = linear_amplitude_calibration(
            final_reconstructed, batch_x, q=q, per_channel=per_ch
        )
        return final_reconstructed
