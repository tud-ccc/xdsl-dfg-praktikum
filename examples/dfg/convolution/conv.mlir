#identity = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
dfg.process @conv inputs(%arg0: tensor<1x8x32x32xf32>) outputs(%arg1: tensor<1x16x30x30xf32>)
{
    dfg.loop inputs(%arg0) outputs(%arg1)
    {
        %in_port = dfg.pull %arg0 : tensor<1x8x32x32xf32>
        %zero = arith.constant 0.0 : f32
        %weight = arith.constant dense<3.14> : tensor<16x8x3x3xf32>
        %empty = tensor.empty() : tensor<1x16x30x30xf32>
        %init = linalg.fill ins(%zero: f32) outs(%empty: tensor<1x16x30x30xf32>) -> tensor<1x16x30x30xf32>
        %conv = linalg.conv_2d_nchw_fchw {strides = dense<1> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}
                ins(%in_port, %weight: tensor<1x8x32x32xf32>, tensor<16x8x3x3xf32>) outs(%init: tensor<1x16x30x30xf32>) -> tensor<1x16x30x30xf32>
        dfg.push %conv to %arg1: tensor<1x16x30x30xf32>
    }
}
dfg.process @relu inputs(%arg0: tensor<1x16x30x30xf32>) outputs(%arg1: tensor<1x16x30x30xf32>)
{
    dfg.loop inputs(%arg0) outputs(%arg1)
    {
        %in_port = dfg.pull %arg0 : tensor<1x16x30x30xf32>
        %zero = arith.constant 0.0 : f32
        %empty = tensor.empty() : tensor<1x16x30x30xf32>
        %relu = linalg.generic {indexing_maps = [#identity, #identity], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
                ins(%in_port: tensor<1x16x30x30xf32>) outs(%empty: tensor<1x16x30x30xf32>)
        {
        ^bb0(%in: f32, %out: f32):
            %0 = arith.maximumf %in, %zero : f32
            linalg.yield %0 : f32
        } -> tensor<1x16x30x30xf32>
        dfg.push %relu to %arg1: tensor<1x16x30x30xf32>
    }
}
dfg.region @graph inputs(%arg0: tensor<1x8x32x32xf32>) outputs(%arg1: tensor<1x16x30x30xf32>) attributes {dfg.observe}
{
    %in0, %out0 = dfg.channel(4) : tensor<1x16x30x30xf32>
    dfg.instantiate @conv inputs(%arg0) outputs(%in0) : (tensor<1x8x32x32xf32>) -> tensor<1x16x30x30xf32>
    dfg.instantiate @relu inputs(%out0) outputs(%arg1) : (tensor<1x16x30x30xf32>) -> tensor<1x16x30x30xf32>
}
