"""
This file defines all BusterNet related custom layers with compatibility for newer Keras versions
"""
from __future__ import print_function
import keras
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Layer, Input, Lambda
from keras.layers import BatchNormalization, Activation, Concatenate
from keras.models import Model
import keras.backend as K
import sys
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

print(f"Using Keras version: {keras.__version__}")

def std_norm_along_chs(x) :
    '''Data normalization along the channle axis
    Input:
        x = tensor4d, (n_samples, n_rows, n_cols, n_feats)
    Output:
        xn = tensor4d, same shape as x, normalized version of x
    '''
    avg = K.mean(x, axis=-1, keepdims=True)
    std = K.maximum(1e-4, K.std(x, axis=-1, keepdims=True))
    return (x - avg) / std

# Define output shape function for std_norm_along_chs
def std_norm_output_shape(input_shape):
    return input_shape

def BnInception(x, nb_inc=16, inc_filt_list=[(1,1), (3,3), (5,5)], name='uinc') :
    '''Basic Google inception module with batch normalization
    '''
    uc_list = []
    for idx, ftuple in enumerate( inc_filt_list ) :
        uc = Conv2D( nb_inc, ftuple, activation='linear', padding='same', name=name+'_c%d' % idx)(x)
        uc_list.append(uc)
    if ( len( uc_list ) > 1 ) :
        uc_merge = Concatenate( axis=-1, name=name+'_merge')(uc_list)
    else :
        uc_merge = uc_list[0]
    uc_norm = BatchNormalization(name=name+'_bn')(uc_merge)
    xn = Activation('relu', name=name+'_re')(uc_norm)
    return xn

class SelfCorrelationPercPooling( Layer ) :
    '''Custom Self-Correlation Percentile Pooling Layer
    '''
    def __init__( self, nb_pools=256, **kwargs ) :
        self.nb_pools = nb_pools
        super( SelfCorrelationPercPooling, self ).__init__( **kwargs )
    def build( self, input_shape ) :
        self.built = True
    def call( self, x, mask=None ) :
        # Parse input feature shape
        bsize, nb_rows, nb_cols, nb_feats = K.int_shape( x )
        nb_maps = nb_rows * nb_cols

        # Reshape input tensor to 3D
        x_3d = K.reshape( x, (-1, nb_maps, nb_feats) )

        # Compute self-correlation
        x_corr_3d = K.batch_dot(x_3d, K.permute_dimensions(x_3d, (0, 2, 1))) / nb_feats

        # Reshape back to 4D
        x_corr = K.reshape( x_corr_3d, (-1, nb_rows, nb_cols, nb_maps) )

        # Apply top_k pooling
        if ( self.nb_pools is not None ) :
            x_sort, _ = K.tf.nn.top_k(x_corr, k=nb_maps, sorted=True)
            # Get evenly spaced indices
            indices = K.cast(K.round(K.tf.linspace(0.0, K.cast(nb_maps-1, 'float32'), self.nb_pools)), 'int32')
            # Gather from sorted
            x_pool = K.tf.gather(x_sort, indices, axis=-1)
        else:
            x_pool = x_corr

        return x_pool

    def compute_output_shape( self, input_shape ) :
        bsize, nb_rows, nb_cols, nb_feats = input_shape
        nb_pools = self.nb_pools if ( self.nb_pools is not None ) else ( nb_rows * nb_cols - 1 )
        return (bsize, nb_rows, nb_cols, nb_pools)

class BilinearUpSampling2D( Layer ) :
    '''Custom 2x bilinear upsampling layer
    '''
    def call( self, x, mask=None ) :
        bsize, nb_rows, nb_cols, nb_filts = K.int_shape(x)
        new_size = (nb_rows * 2, nb_cols * 2)
        return K.tf.image.resize(x, new_size, method='bilinear')

    def compute_output_shape( self, input_shape ) :
        bsize, nb_rows, nb_cols, nb_filts = input_shape
        return (bsize, nb_rows * 2, nb_cols * 2, nb_filts)

class ResizeBack( Layer ) :
    '''Custom bilinear resize layer
    '''
    def call( self, x ) :
        t, r = x
        new_size = (K.shape(r)[1], K.shape(r)[2])
        return K.tf.image.resize(t, new_size, method='bilinear')

    def compute_output_shape( self, input_shapes ) :
        tshape, rshape = input_shapes
        return (tshape[0], ) + rshape[1:3] + (tshape[-1], )

class Preprocess( Layer ) :
    """Basic preprocess layer for BusterNet
    """
    def call( self, x, mask=None ) :
        # Parse input image shape
        bsize, nb_rows, nb_cols, nb_colors = K.int_shape(x)
        if (nb_rows != 256) or (nb_cols !=256) :
            # Resize image if different from (256,256)
            x256 = K.tf.image.resize(x, [256, 256], method='bilinear', name='resize')
        else :
            x256 = x
        # Remove channel mean if needed
        xout = x256 - K.constant([103.939, 116.779, 123.68], shape=[1, 1, 3])
        return xout

    def compute_output_shape( self, input_shape ) :
        return (input_shape[0], 256, 256, 3)

def create_cmfd_similarity_branch( img_shape=(256,256,3),
                                   nb_pools=100,
                                   name='simiDet' ) :
    '''Create the similarity branch for copy-move forgery detection
    '''
    img_input = Input( shape=img_shape, name=name+'_in' )

    # VGG16 Conv Featex
    bname = name + '_cnn'
    # Block 1
    x1 = Conv2D(64, (3, 3), activation='relu', padding='same', name=bname+'_b1c1')(img_input)
    x1 = Conv2D(64, (3, 3), activation='relu', padding='same', name=bname+'_b1c2')(x1)
    x1 = MaxPooling2D((2, 2), strides=(2, 2), name=bname+'_b1p')(x1)
    # Block 2
    x2 = Conv2D(128, (3, 3), activation='relu', padding='same', name=bname+'_b2c1')(x1)
    x2 = Conv2D(128, (3, 3), activation='relu', padding='same', name=bname+'_b2c2')(x2)
    x2 = MaxPooling2D((2, 2), strides=(2, 2), name=bname+'_b2p')(x2)
    # Block 3
    x3 = Conv2D(256, (3, 3), activation='relu', padding='same', name=bname+'_b3c1')(x2)
    x3 = Conv2D(256, (3, 3), activation='relu', padding='same', name=bname+'_b3c2')(x3)
    x3 = Conv2D(256, (3, 3), activation='relu', padding='same', name=bname+'_b3c3')(x3)
    x3 = MaxPooling2D((2, 2), strides=(2, 2), name=bname+'_b3p')(x3)
    # Block 4
    x4 = Conv2D(512, (3, 3), activation='relu', padding='same', name=bname+'_b4c1')(x3)
    x4 = Conv2D(512, (3, 3), activation='relu', padding='same', name=bname+'_b4c2')(x4)
    x4 = Conv2D(512, (3, 3), activation='relu', padding='same', name=bname+'_b4c3')(x4)
    x4 = MaxPooling2D((2, 2), strides=(2, 2), name=bname+'_b4p')(x4)
    # Local Std-Norm Normalization (within each sample)
    xx = Lambda(std_norm_along_chs, output_shape=std_norm_output_shape, name=bname+'_sn')(x4)

    # Self Correlation Pooling
    bname = name + '_corr'
    # Self Correlation
    xcorr = SelfCorrelationPercPooling(nb_pools, name=bname+'_corr')(xx)
    # Global Batch Normalization (across samples)
    xn = BatchNormalization(name=bname+'_bn')(xcorr)

    # Deconvolution Network
    patch_list = [(1,1),(3,3),(5,5)]
    # MultiPatch Featex
    bname = name + '_dconv'
    f16  = BnInception(xn, 8, patch_list, name=bname+'_mpf')
    # Deconv x2
    f32  = BilinearUpSampling2D(name=bname+'_bx2')(f16)
    dx32 = BnInception(f32, 6, patch_list, name=bname+'_dx2')
    # Deconv x4
    f64a = BilinearUpSampling2D(name=bname+'_bx4a')(f32)
    f64b = BilinearUpSampling2D(name=bname+'_bx4b')(dx32)
    f64  = Concatenate(axis=-1, name=name+'_dx4_m')([f64a, f64b])
    dx64 = BnInception(f64, 4, patch_list, name=bname+'_dx4')
    # Deconv x8
    f128a = BilinearUpSampling2D(name=bname+'_bx8a')(f64a)
    f128b = BilinearUpSampling2D(name=bname+'_bx8b')(dx64)
    f128  = Concatenate(axis=-1, name=name+'_dx8_m')([f128a, f128b])
    dx128 = BnInception(f128, 2, patch_list, name=bname+'_dx8')
    # Deconv x16
    f256a = BilinearUpSampling2D(name=bname+'_bx16a')(f128a)
    f256b = BilinearUpSampling2D(name=bname+'_bx16b')(dx128)
    f256  = Concatenate(axis=-1, name=name+'_dx16_m')([f256a,f256b])
    dx256 = BnInception(f256, 2, patch_list, name=bname+'_dx16')
    # Summerize
    fm256 = Concatenate(axis=-1,name=name+'_mfeat')([f256a,dx256])
    masks = BnInception(fm256, 2, [(5,5),(7,7),(11,11)], name=bname+'_dxF')

    # Output for Auxiliary Task
    pred_mask = Conv2D(1, (3,3), activation='sigmoid', name=name+'_pred_mask', padding='same')(masks)

    # End to End
    model = Model(inputs=img_input, outputs=pred_mask, name=name)
    return model

def create_cmfd_manipulation_branch(img_shape=(256,256,3), name='maniDet'):
    '''Create the manipulation branch for copy-move forgery detection
    '''
    # Input
    img_input = Input(shape=img_shape, name=name+'_in')

    # VGG16 Conv Featex
    bname = name + '_cnn'
    # Block 1
    x1 = Conv2D(64, (3, 3), activation='relu', padding='same', name=bname+'_b1c1')(img_input)
    x1 = Conv2D(64, (3, 3), activation='relu', padding='same', name=bname+'_b1c2')(x1)
    x1 = MaxPooling2D((2, 2), strides=(2, 2), name=bname+'_b1p')(x1)
    # Block 2
    x2 = Conv2D(128, (3, 3), activation='relu', padding='same', name=bname+'_b2c1')(x1)
    x2 = Conv2D(128, (3, 3), activation='relu', padding='same', name=bname+'_b2c2')(x2)
    x2 = MaxPooling2D((2, 2), strides=(2, 2), name=bname+'_b2p')(x2)
    # Block 3
    x3 = Conv2D(256, (3, 3), activation='relu', padding='same', name=bname+'_b3c1')(x2)
    x3 = Conv2D(256, (3, 3), activation='relu', padding='same', name=bname+'_b3c2')(x3)
    x3 = Conv2D(256, (3, 3), activation='relu', padding='same', name=bname+'_b3c3')(x3)
    x3 = MaxPooling2D((2, 2), strides=(2, 2), name=bname+'_b3p')(x3)
    # Block 4
    x4 = Conv2D(512, (3, 3), activation='relu', padding='same', name=bname+'_b4c1')(x3)
    x4 = Conv2D(512, (3, 3), activation='relu', padding='same', name=bname+'_b4c2')(x4)
    x4 = Conv2D(512, (3, 3), activation='relu', padding='same', name=bname+'_b4c3')(x4)
    x4 = MaxPooling2D((2, 2), strides=(2, 2), name=bname+'_b4p')(x4)
    # Local Std-Norm Normalization (within each sample)
    xx = Lambda(std_norm_along_chs, output_shape=std_norm_output_shape, name=bname+'_sn')(x4)

    # Deconvolution Network
    patch_list = [(1,1),(3,3),(5,5)]
    # MultiPatch Featex
    bname = name + '_dconv'
    f16  = BnInception(xx, 8, patch_list, name=bname+'_mpf')
    # Deconv x2
    f32  = BilinearUpSampling2D(name=bname+'_bx2')(f16)
    dx32 = BnInception(f32, 6, patch_list, name=bname+'_dx2')
    # Deconv x4
    f64a = BilinearUpSampling2D(name=bname+'_bx4a')(f32)
    f64b = BilinearUpSampling2D(name=bname+'_bx4b')(dx32)
    f64  = Concatenate(axis=-1, name=name+'_dx4_m')([f64a, f64b])
    dx64 = BnInception(f64, 4, patch_list, name=bname+'_dx4')
    # Deconv x8
    f128a = BilinearUpSampling2D(name=bname+'_bx8a')(f64a)
    f128b = BilinearUpSampling2D(name=bname+'_bx8b')(dx64)
    f128  = Concatenate(axis=-1, name=name+'_dx8_m')([f128a, f128b])
    dx128 = BnInception(f128, 2, patch_list, name=bname+'_dx8')
    # Deconv x16
    f256a = BilinearUpSampling2D(name=bname+'_bx16a')(f128a)
    f256b = BilinearUpSampling2D(name=bname+'_bx16b')(dx128)
    f256  = Concatenate(axis=-1, name=name+'_dx16_m')([f256a,f256b])
    dx256 = BnInception(f256, 2, patch_list, name=bname+'_dx16')
    # Summerize
    fm256 = Concatenate(axis=-1,name=name+'_mfeat')([f256a,dx256])
    masks = BnInception(fm256, 2, [(5,5),(7,7),(11,11)], name=bname+'_dxF')

    # Output for Auxiliary Task
    pred_mask = Conv2D(1, (3,3), activation='sigmoid', name=name+'_pred_mask', padding='same')(masks)

    # End to End
    model = Model(inputs=img_input, outputs=pred_mask, name=name)
    return model

def create_BusterNet_testing_model(weight_file=None):
    '''Create the BusterNet testing model with pretrained weights
    '''
    # Image input
    img_in = Input(shape=(None, None, 3), name='image_in')

    # Preprocessing
    img_in_256 = Preprocess(name='preprocess')(img_in)

    # 1. SimiDet branch
    simi_branch = create_cmfd_similarity_branch(name='simiFeatex')
    simi_feat = simi_branch(img_in_256)

    # 2. ManiDet branch
    mani_branch = create_cmfd_manipulation_branch(name='maniFeatex')
    mani_feat = mani_branch(img_in_256)

    # 3. Merge branch
    merged = Concatenate(axis=-1, name='merge')([simi_feat, mani_feat])
    # Fusion conv
    fus_feat = []
    for idx, ks in enumerate([(1,1),(3,3),(5,5)]):
        fus_feat.append(Conv2D(3, ks, activation='relu', padding='same', name='fusion_c%d'%idx)(merged))

    fused = Concatenate(axis=-1, name='fusion_merge')(fus_feat)
    fused_bn = BatchNormalization(name='fusion_bn')(fused)
    fused_act = Activation('relu', name='fusion_re')(fused_bn)
    masks_out = Conv2D(3, (3,3), activation='sigmoid', name='pred_mask', padding='same')(fused_act)

    # Resizing back to original size
    masks_out_ori = ResizeBack(name='restore')([masks_out, img_in])

    # Complete model
    model = Model(inputs=img_in, outputs=masks_out_ori)

    # Load pretrained weights
    if weight_file and (weight_file is not None):
        try:
            model.load_weights(weight_file)
            print(f"INFO: successfully load pretrained weights from {weight_file}")
        except Exception as e:
            print(f"INFO: fail to load pretrained weights from {weight_file} for reason: {str(e)}")

    return model