dfg.process @fanout inputs(%in: f32) outputs(%a: f32, %b: f32, %c: f32)
{
    dfg.loop inputs(%in) outputs(%a, %b, %c)
    {
        %x = dfg.pull %in : f32
        dfg.push %x to %a : f32
        dfg.push %x to %b : f32
        dfg.push %x to %c : f32
    }
}
dfg.process @double inputs(%in: f32) outputs(%out: f32)
{
    dfg.loop inputs(%in) outputs(%out)
    {
        %x = dfg.pull %in : f32
        %two = arith.constant 2.000000e+00 : f32
        %y = arith.mulf %x, %two : f32
        dfg.push %y to %out : f32
    }
}
dfg.process @square inputs(%in: f32) outputs(%out: f32)
{
    dfg.loop inputs(%in) outputs(%out)
    {
        %x = dfg.pull %in : f32
        %y = arith.mulf %x, %x : f32
        dfg.push %y to %out : f32
    }
}
dfg.process @negate inputs(%in: f32) outputs(%out: f32)
{
    dfg.loop inputs(%in) outputs(%out)
    {
        %x = dfg.pull %in : f32
        %zero = arith.constant 0.000000e+00 : f32
        %y = arith.subf %zero, %x : f32
        dfg.push %y to %out : f32
    }
}
dfg.process @sum inputs(%p: f32, %q: f32, %r: f32) outputs(%out: f32)
{
    dfg.loop inputs(%p, %q, %r) outputs(%out)
    {
        %x = dfg.pull %p : f32
        %y = dfg.pull %q : f32
        %z = dfg.pull %r : f32
        %xy = arith.addf %x, %y : f32
        %xyz = arith.addf %xy, %z : f32
        dfg.push %xyz to %out : f32
    }
}
dfg.region @graph inputs(%src: f32) outputs(%result: f32) attributes {dfg.observe}
{
    %fa_in, %fa_out = dfg.channel(4) : f32
    %fb_in, %fb_out = dfg.channel(4) : f32
    %fc_in, %fc_out = dfg.channel(4) : f32

    %sa_in, %sa_out = dfg.channel(4) : f32
    %sb_in, %sb_out = dfg.channel(4) : f32
    %sc_in, %sc_out = dfg.channel(4) : f32

    dfg.instantiate @fanout inputs(%src) outputs(%fa_in, %fb_in, %fc_in) : (f32) -> (f32, f32, f32)
    dfg.instantiate @double inputs(%fa_out) outputs(%sa_in) : (f32) -> f32
    dfg.instantiate @square inputs(%fb_out) outputs(%sb_in) : (f32) -> f32
    dfg.instantiate @negate inputs(%fc_out) outputs(%sc_in) : (f32) -> f32
    dfg.instantiate @sum inputs(%sa_out, %sb_out, %sc_out) outputs(%result) : (f32, f32, f32) -> f32
}
