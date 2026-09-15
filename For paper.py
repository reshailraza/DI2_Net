import tensorflow as tf
from tensorflow.keras import layers, models
#from For_Testing import *
from helper1516 import *
np.random.seed(19)
from sklearn.model_selection import train_test_split
import numpy as np
from keras import backend
from keras.layers import BatchNormalization, Dropout, Flatten, Lambda
from keras.layers.advanced_activations import ELU, LeakyReLU
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
from keras.regularizers import l2
from sklearn.decomposition import PCA
import pandas as pd
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from sklearn.model_selection import KFold

backend.set_image_data_format('channels_first')
print(backend.image_data_format())
smooth = 1.
dropout_rate = 0.5
act = "relu"
###############################################################################

def fn_mask(x):
    from scipy.io import loadmat
    mask = loadmat('mask.mat')['mask'].astype(np.float)
    return multiply_constant(x, mask)


##########################################################################################################
from keras import backend
backend.set_image_data_format('channels_first')
print(backend.image_data_format())

lr = 0.001
beta_1 = 0.5



x0_20_2d_exp = PHI_meas_16x15[key_1]
y0_20_2d_exp = MU[key_1]
total_num_20_2d_exp = x0_20_2d_exp.shape[0]

# ---- Sampling Technique: Systematic Sampling ----
total_selected_samples = 10000
step = total_num_20_2d_exp // total_selected_samples   # sampling interval
indices_20_2d_exp = np.arange(0, total_num_20_2d_exp, step)[:total_selected_samples]

# Subset the data
x0_20_2d_exp = x0_20_2d_exp[indices_20_2d_exp]
y0_20_2d_exp = y0_20_2d_exp[indices_20_2d_exp]

# ---- Split into train / val / test ----
test_num_20_2d_exp = 500
val_num_20_2d_exp = 1000

X_train_20_2d_exp, x_test_20_2d_exp, Y_train_20_2d_exp, y_test_20_2d_exp, id_train_20_2d_exp, id_test_20_2d_exp = train_test_split(
    x0_20_2d_exp, y0_20_2d_exp, indices_20_2d_exp, test_size=test_num_20_2d_exp, random_state=1)

x_train_20_2d_exp, x_val_20_2d_exp, y_train_20_2d_exp, y_val_20_2d_exp, id_train_20_2d_exp, id_val_20_2d_exp = train_test_split(
    X_train_20_2d_exp, Y_train_20_2d_exp, id_train_20_2d_exp, test_size=val_num_20_2d_exp, random_state=2)

# ---- Wrap into lists (for multi-output compatibility) ----
x_train_20_2d_exp = [x_train_20_2d_exp]
x_val_20_2d_exp = [x_val_20_2d_exp]
x_test_20_2d_exp = [x_test_20_2d_exp]

y_train_20_2d_exp = [y_train_20_2d_exp[:, [0]], y_train_20_2d_exp[:, [1]]]
y_val_20_2d_exp   = [y_val_20_2d_exp[:, [0]], y_val_20_2d_exp[:, [1]]]
y_test_20_2d_exp  = [y_test_20_2d_exp[:, [0]], y_test_20_2d_exp[:, [1]]]

# ---- Define Input ----
PHI_meas_in_20_2d_exp = PHI_meas_16x15[key_1]
input_shape_20_2d_exp = PHI_meas_in_20_2d_exp.shape[1:]
input_20_2d_exp = Input(input_shape_20_2d_exp)
input_20_2d_exp.shape

print(f"Final input_20_2d_exp shape for model: {input_20_2d_exp.shape}")

def conv_module(x, K, kX, kY, chanDim, padding="same"):
    # Fixed strides=(1,1) and padding='same' to keep spatial dims stable (so attention works well)
    x = Conv2D(K, (kX, kY), strides=(1, 1), padding=padding, data_format='channels_first')(x)
    x = BatchNormalization(axis=chanDim)(x)
    x = Activation("relu")(x)

    x = Conv2D(K, (kX, kY), strides=(1, 1), padding=padding, data_format='channels_first')(x)
    x = BatchNormalization(axis=chanDim)(x)
    x = Activation("relu")(x)
    return x

def inception_module(x, num_filters, chanDim):
    # 1x1 Convolution using conv_module
    conv_1x1 = conv_module(x, num_filters, 1, 1, chanDim)

    # 3x3 Convolution using conv_module
    conv_3x3 = conv_module(x, num_filters, 3, 3, chanDim)

    # 5x5 Convolution using conv_module
    conv_5x5 = conv_module(x, num_filters, 5, 5, chanDim)
    #conv_7x7 = conv_module(x, num_filters, 7, 7, chanDim)
    

    # MaxPooling followed by 1x1 Convolution (projection)
    pool_proj = MaxPooling2D((3, 3), strides=(1, 1), padding='same', data_format='channels_first')(x)
    pool_proj = Conv2D(num_filters, (1, 1), padding='same', activation='relu', data_format='channels_first')(pool_proj)

    #Concatenate the outputs along the channel dimension
    x = layers.Concatenate(axis=chanDim)([conv_1x1, conv_3x3, conv_5x5, pool_proj])
    # x = layers.Concatenate(axis=chanDim)([conv_1x1, conv_3x3, conv_5x5])
    return x

def channel_attention_block(x, ratio=8, chanDim=1):
    """
    Channel attention module adapted for channels_first format.
    Input x shape: (batch, C, H, W)
    Returns: (scaled feature map, channel_weights) if return_weights True,
             else scaled feature map.
    """
    # number of channels (int)
    channel = int(x.shape[chanDim])

    # Global pooling (channels_first)
    avg_pool = GlobalAveragePooling2D(data_format='channels_first')(x)  # (batch, C)
    max_pool = GlobalMaxPooling2D(data_format='channels_first')(x)      # (batch, C)

    # reshape to (batch, C, 1, 1) so Conv2D with data_format='channels_first' can be used as MLP
    avg_pool = Reshape((channel, 1, 1))(avg_pool)
    max_pool = Reshape((channel, 1, 1))(max_pool)

    # Shared MLP implemented with Conv2D 1x1 using channels_first
    shared_layer_one = Conv2D(channel // ratio, (1, 1), activation='relu', use_bias=True,
                              data_format='channels_first')
    shared_layer_two = Conv2D(channel, (1, 1), activation='sigmoid', use_bias=True,
                              data_format='channels_first')

    # pass through shared MLP
    avg_out = shared_layer_two(shared_layer_one(avg_pool))
    max_out = shared_layer_two(shared_layer_one(max_pool))

    # Combine
    cbam_out = Add()([avg_out, max_out])   # shape (batch, C, 1, 1)
    # Broadcast multiply with input feature map (channels_first)
    x_out = Multiply()([x, cbam_out])
    return x_out
    # if return_weights:
    #     return x_out, cbam_out
    # else:
    #     return x_out

def feature_extraction_block(x, num_filters, chanDim=1):
    # First Conv2D, BatchNormalization, and ReLU
    x = Conv2D(num_filters, (3, 3), padding="same", activation = 'relu',
               data_format='channels_first')(x)
    x = BatchNormalization(axis=chanDim)(x)
    x = ReLU()(x)

    # Second Conv2D, BatchNormalization, and ReLU
    x = Conv2D(num_filters, (3, 3), padding="same",activation = 'relu',
               data_format='channels_first')(x)
    x = BatchNormalization(axis=chanDim)(x)
    x = ReLU()(x)


    return x
def Build_model(input_, num_class=1, return_attention=True):
    base_filters = 8
    chanDim = 1  # channels_first

    x1 = feature_extraction_block(input_, base_filters, chanDim)

    for i in range(3):
        x1 = inception_module(x1, base_filters//2, chanDim)
    
    x1 = channel_attention_block(x1, chanDim=chanDim)
    # after_attention = x1  # store post-attention features if requested
    #x1 = AveragePooling2D((2, 2))(x1)

    x_flat = Flatten()(x1)  # flattens channels_first to (batch, N)
    x_flat = Dense(64, activation='relu')(x_flat)
    x_flat = BatchNormalization()(x_flat)

    x_flat = Dense(128, activation='relu')(x_flat)
    x_flat = BatchNormalization()(x_flat)

    xa = Dense(256, activation='relu')(x_flat)
    xa = BatchNormalization()(xa)
    xa = Dense(4096, activation='relu')(xa)
    xa = BatchNormalization()(xa)
    x_spatial = Reshape((1, 64, 64))(xa) 

    # for _ in range(3):
    #     x_spatial = inception_module(x_spatial, 8, chanDim)

    # # --- FINAL SPLIT (Output Heads) ---
    
    # Head for Absorption (mu_a)
    # xa = Conv2D(1, (1, 1), activation='softplus')(x_spatial)
    xa = Lambda(fn_mask)(x_spatial)
    output_a = BatchNormalization(axis=1)(xa)

    # Head for Scattering (mu_sp)
    # xs = Conv2D(1, (1, 1), activation='sigmoid')(x_spatial)
    xs = Lambda(fn_mask)(x_spatial)
    output_s = BatchNormalization(axis=1)(xs)

    model = models.Model(inputs=input_, outputs=[output_a, output_s])
    return model

model = Build_model(input_20_2d_exp)
model.summary()

metrics = ['mae', 'mse', 'mape', 'msle', 'logcosh', 'cosine_similarity']

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=metrics
)

total_layers = len(model.layers)
print(total_layers)
history=model.fit(x_train_20_2d_exp, y_train_20_2d_exp, validation_data=(x_val_20_2d_exp, y_val_20_2d_exp), batch_size=64, epochs=2, verbose=1)

plt.figure(figsize=(8, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss ')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.grid(True)
plt.savefig(f'model_loss.png')
plt.close()
print("Final Validation Loss:", history.history['val_loss'][-1])

# Print the final training loss after training
print("Final Training Loss:", history.history['loss'][-1])
model_name = "DI2_Net"
model.save(model_name + ".h5")

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# 1. Load the Model
# We must include fn_mask in custom_objects so Keras knows how to handle the Lambda layer
model_path = 'DI2_Net.h5'
model = load_model(model_path, custom_objects={'fn_mask': fn_mask})


model.compile(
    optimizer="adam",
    loss="mse",
    metrics=metrics
)

def quantify_final_results(s_num_list, dataset_name='training'):
    # Generate predictions
    # Ensure x_val is the correct shape (Samples, Channels, H, W)
    preds = model.predict(x_val_20_2d_exp)
    
    # Ground Truth from your MU dictionary
    gt_all = MU[dataset_name]
    
    print(f"{'Sample':<8} | {'Src':<6} | {'Target Contrast':<15} | {'Leak Contrast':<15} | {'Cross-talk %':<12}")
    print("-" * 75)

    for s_num in s_num_list:
        # Prediction channels (0: mu_a, 1: mu_sp)
        # Note: Depending on your build, indices might be [0][s_num] and [1][s_num]
        p_a = preds[0][s_num, 0]
        p_s = preds[1][s_num, 0]
        
        # GT channels
        g_a = gt_all[s_num, 0]
        g_s = gt_all[s_num, 1]

        # Check crosstalk from mu_a -> mu_sp
        for src_label, gt_img, target_p, leak_p in [("mu_a", g_a, p_a, p_s), ("mu_sp", g_s, p_s, p_a)]:
            # Create inclusion mask
            bg = np.median(gt_img)
            mask = np.abs(gt_img - bg) > (0.5 * np.max(np.abs(gt_img - bg)))
            
            if not np.any(mask): continue

            # Calculate Contrast
            t_con = np.mean(target_p[mask]) - np.median(target_p[~mask])
            l_con = np.mean(leak_p[mask]) - np.median(leak_p[~mask])
            
            ct_factor = (l_con / t_con) * 100 if abs(t_con) > 1e-7 else np.inf
            
            print(f"{s_num:<8} | {src_label:<6} | {t_con:15.6f} | {l_con:15.6f} | {ct_factor:11.2f}%")


    """
    Loads data, runs prediction, and calculates crosstalk for a list of samples.
    """
    # 1. Get the Model Predictions
    # Assuming x_val_20_2d_exp is your input tensor
    # If the model is already in memory, we use it directly:
    predictions = model.predict(x_val_20_2d_exp) 
    # predictions[0] is mu_a, predictions[1] is mu_sp
    
    # 2. Prepare the Ground Truth (MU)
    # MU shape is usually (Samples, 2, 64, 64)
    gt_all = MU[dataset_name]

    print(f"--- Quantifying Cross-Talk for {dataset_name} set ---")
    
    all_results = []

    for s_num in s_num_list:
        # Extract specific sample
        gt_a = gt_all[s_num, 0]
        gt_s = gt_all[s_num, 1]
        
        pred_a = predictions[0][s_num, 0] # Extract mu_a channel
        pred_s = predictions[1][s_num, 0] # Extract mu_sp channel
        
        sample_results = {"Sample": s_num}
        
        # Mapping for the loop: 0 is mu_a source, 1 is mu_sp source
        channels = [
            {"name": "mu_a", "gt": gt_a, "target_pred": pred_a, "leak_pred": pred_s},
            {"name": "mu_sp", "gt": gt_s, "target_pred": pred_s, "leak_pred": pred_a}
        ]

        print(f"\n[Sample {s_num}]")
        
        for ch in channels:
            # Create a mask for the inclusion based on GT
            bg_val = np.median(ch["gt"])
            inclusion_mask = np.abs(ch["gt"] - bg_val) > (0.5 * np.max(np.abs(ch["gt"] - bg_val)))
            
            if not np.any(inclusion_mask):
                print(f"  {ch['name']}: No inclusion found in Ground Truth.")
                continue

            # Calculate Contrast in the intended channel
            target_contrast = np.mean(ch["target_pred"][inclusion_mask]) - np.median(ch["target_pred"][~inclusion_mask])
            
            # Calculate Contrast in the "leak" channel
            leak_contrast = np.mean(ch["leak_pred"][inclusion_mask]) - np.median(ch["leak_pred"][~inclusion_mask])
            
            # Cross-talk Factor
            if abs(target_contrast) < 1e-7:
                ct_factor = np.inf
            else:
                ct_factor = (leak_contrast / target_contrast) * 100

            print(f"  Source {ch['name']}:")
            print(f"    Target Contrast: {target_contrast:.6f}")
            print(f"    Leakage Contrast: {leak_contrast:.6f}")
            print(f"    Cross-talk Factor: {ct_factor:.2f}%")
            
            sample_results[ch['name']] = ct_factor
            
        all_results.append(sample_results)
    
    return all_results

# Execute for the first 10 samples
results = quantify_final_results(range(8), dataset_name='calibrated')

PHI_meas_16x15_={}

# PHI_meas_16x15_['training_16']=PHI_meas_16x15['training_16']
PHI_meas_16x15_[key_1]=PHI_meas_16x15[key_1]
PHI_meas_16x15_['calibrated_16']=PHI_meas_16x15['calibrated_16']
PHI_meas_16x15_['calibrated']=PHI_meas_16x15['calibrated']
MU_deep_De = {}   #dense net output

import keras
loaded_2 = keras.models.load_model("DI2_Net.h5")
model_20_de = loaded_2
model_20_de.summary()
total_layers = len(model_20_de.layers)
print(total_layers)

def obtain_results3(param_model=model_20_de, param_input=input_for_model, weights=None, sel=slice(2), sel_bg=slice(4, 6),
                   print_summary=False, exclude_keys=[]):
    global MU_deep_De, deep_output, input_for_model
    set_model(param_model)
    if weights is not None:
        set_weights(weights)
    if param_input is not input_for_model:
        if isinstance(param_input, list):
            input_for_model = {}
            for k in param_input[0].keys():
                if k in exclude_keys:
                    continue
                input_for_model[k] = [inp[k] for inp in param_input]
        else:
            input_for_model = param_input.copy()
            for k in exclude_keys:
                input_for_model.pop(k)
    deep_output = {}
    for k, v in input_for_model.items():
        deep_output[k] = model_20_de.predict(v)
    if print_summary:
        model_20_de.summary()
    if isinstance(deep_output[list(deep_output.keys())[0]], list):
        for k, v in deep_output.items():
            if isinstance(sel, int):
                MU_deep_De[k] = v[sel]
            elif isinstance(sel, slice):
                MU_deep_De[k] = np.concatenate(v[sel], axis=1)
            else:
                MU_deep_De[k] = np.concatenate([v[i] for i in sel], axis=1)
            if isinstance(sel_bg, int):
                MU0_deep[k] = v[sel_bg]
            elif isinstance(sel_bg, slice):
                MU0_deep[k] = np.concatenate(v[sel_bg], axis=1)
            else:
                MU0_deep[k] = np.concatenate([v[i] for i in sel_bg], axis=1)
    else:
        MU_deep_De = deep_output
    for k in deep_output.keys():
        if k in train_names:
            datasets[k].set_MU_deep(MU_deep_De[k])
    return MU_deep_De

MU_deep_De = obtain_results3(model_20_de,param_input=[PHI_meas_16x15_],sel_bg=1)


def plot_result(s_num, dataset_name='training', color_range='normal', vmin=None, vmax=None,
                roc=None, roc_index=None, correction=True, contrast=False, title=None):
    if correction:
        MU_iter_ = MU_iter_corrected
    else:
        MU_iter_ = MU_iter_uncorrected
    if not isinstance(vmin, list) or len(vmin) != 2:
        vmin = [None, None]
    if not isinstance(vmax, list) or len(vmax) != 2:
        vmax = [None, None]
    if title is None:
        title = ''
    title = str(title)
    scale = d[dataset_name][s_num] / 2
    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(nrows=2, ncols=3, sharex=True, sharey=True, figsize=(12, 10), gridspec_kw={'hspace': 0.1, 'wspace': 0.1})
    plt.rcParams.update({'font.size': 18})
    fig.suptitle(title,fontsize=10)
    plt.rcParams.update({'font.size': 10})
    axes = axes.flatten()
    for ax in axes:
        ax.set_aspect('equal')
    image_dense = MU_deep_De[dataset_name][s_num]
    truth_image = MU[dataset_name][s_num]
    standard_image = MU_iter_[dataset_name][s_num]
    try:
        image_1d = MU_deep_De[dataset_name][s_num]
    except:
        temp = mask * np.nan
        deep_image = np.concatenate([[temp], [temp]])
    if contrast:
        MU0_ = np.reshape(MU0[dataset_name][s_num], MU0[dataset_name][s_num].shape + (1, 1))
        MU0_deep_ = np.reshape(MU0_deep[dataset_name][s_num], MU0_deep[dataset_name][s_num].shape + (1, 1))
        truth_image /= MU0_
        standard_image /= MU0_
        image_1d /= MU0_deep_

    images = [axes[0].pcolormesh(X2 * scale, Y2 * scale, mask_image(truth_image[0], np.nan), cmap='inferno'),
              axes[1].pcolormesh(X2 * scale, Y2 * scale, mask_image(standard_image[0], np.nan), cmap='inferno'),
              axes[2].pcolormesh(X2 * scale, Y2 * scale, mask_image(image_dense[0], np.nan), cmap='inferno')]

    axes[0].set_title('Ground Truth',fontsize=15)
    axes[1].set_title('TR',fontsize=15)
    axes[2].set_title('CAFNet',fontsize=15)

    axes[0].set_ylabel(r'$\mu_a$', fontsize=20)
    if color_range == 'normal':
        vmin = [0, 0]
        vmax = [np.max(mask_image(truth_image[i], -np.inf)) * 2 for i in range(2)]
    elif color_range == 'auto':
        vmin = [min(np.min(mask_image(truth_image[i], np.inf)), np.min(mask_image(standard_image[i], np.inf)),
                     np.min(mask_image(image_dense[i], np.inf))) for i in range(2)]
        vmax = [max(np.max(mask_image(truth_image[i], -np.inf)), np.max(mask_image(standard_image[i], -np.inf)),
                     np.max(mask_image(image_dense[i], -np.inf))) for i in range(2)]
    if color_range is None:
        fig.colorbar(images[0], ax=axes[0], orientation='horizontal', fraction=.1)
        fig.colorbar(images[1], ax=axes[1], orientation='horizontal', fraction=.1)
        fig.colorbar(images[2], ax=axes[2], orientation='horizontal', fraction=.1)

    else:
        for im in images:
            im.set_clim(vmin=vmin[0], vmax=vmax[0])
        fig.colorbar(images[0], ax=axes[0:3], orientation='horizontal', fraction=.1)
    images = [axes[3].pcolormesh(X2 * scale, Y2 * scale, mask_image(truth_image[1], np.nan), cmap='jet'),
              axes[4].pcolormesh(X2 * scale, Y2 * scale, mask_image(standard_image[1], np.nan), cmap='jet'),
              axes[5].pcolormesh(X2 * scale, Y2 * scale, mask_image(image_dense[1], np.nan),
                                 cmap='jet')]
    axes[3].set_ylabel(r'$\mu^\prime_s$',labelpad=0.9, fontsize=20)
    if color_range is None:
        fig.colorbar(images[0], ax=axes[3], orientation='horizontal', fraction=.1)
        fig.colorbar(images[1], ax=axes[4], orientation='horizontal', fraction=.1)
        fig.colorbar(images[2], ax=axes[5], orientation='horizontal', fraction=.1)
    else:
        for im in images:
            im.set_clim(vmin=vmin[1], vmax=vmax[1])
        fig.colorbar(images[0], ax=axes[3:6], orientation='horizontal', fraction=.1)
    if roc_index is not None:
        roc = roc_data[dataset_name][s_num, roc_index]
    if roc is not None:
        for ax in axes[:3]:
            ax.plot(roc * np.cos(p_theta), roc * np.sin(p_theta), c='#00ff00')
        for ax in axes[3:]:
            ax.plot(roc * np.cos(p_theta), roc * np.sin(p_theta), c='#000000')
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        

for i in [ 9953, 3850,4962, 9984,7039, 130,574,3727,4687,4951,457,8227, 7506]:  #4951    457
#for i in range(len(id_test_20_2d)):
    plot_result(i,key_1,None,title=None)

print(len('calibrated'))
for i in range(len('calibrated')-1):
    plot_result(i,'calibrated',None,title=str(i)+str('_Calibrated'))
    
