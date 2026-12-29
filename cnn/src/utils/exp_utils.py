def write_experiment_params(cfg, file_path):
    with open(file_path, 'w') as f:
        f.write(cfg.dump())


def make_ex_name(cfg):
    if cfg.quant.w_quantizer == None:
        name_w_quantizer = "FP"
    else:
        name_w_quantizer = cfg.quant.w_quantizer
        if cfg.quant.w_qmode == "channel_wise":
            name_w_quantizer = "c_" + name_w_quantizer
        elif cfg.quant.w_qmode == "layer_wise":
            name_w_quantizer = "l_" + name_w_quantizer
    if cfg.quant.x_quantizer == None:
        name_x_quantizer = "FP"
    else:
        name_x_quantizer = cfg.quant.x_quantizer
        if cfg.quant.x_qmode == "channel_wise":
            name_x_quantizer = "c_" + name_x_quantizer
        elif cfg.quant.x_qmode == "layer_wise":
            name_x_quantizer = "l_" + name_x_quantizer

    if cfg.reconst.seq_hard_mode:
        seq_hard_mode = 'seq_hard_mode'
    else:
        seq_hard_mode = 'wo_seq_hard_mode'

    name_quant_mode = "w_" + name_w_quantizer + "__x_" + name_x_quantizer + '_' + cfg.quant.log_path + '_' + seq_hard_mode

    if cfg.quant.w_initializer == None:
        name_w_initializer = "FP"
    else:
        name_w_initializer = cfg.quant.w_initializer
        if cfg.quant.w_initializer_search_mode is not None:
            name_w_initializer = name_w_initializer + '_' + cfg.quant.w_initializer_search_mode
    if cfg.quant.x_initializer == None:
        name_x_initializer = "FP"
    else:
        name_x_initializer = cfg.quant.x_initializer
        if cfg.quant.x_initializer_search_mode is not None:
            name_x_initializer = name_x_initializer + '_' + cfg.quant.x_initializer_search_mode

    name_initializer = "w_" + name_w_initializer + "__x_" + name_x_initializer

    name_action = "from_fp_model"

    if cfg.optim.different_optimizer_mode:
        if cfg.optim.Qparam_x_optimizer == cfg.optim.Qparam_w_optimizer:
            name_optimizer ="{}_for_s_{}_for_others".format(cfg.optim.Qparam_x_optimizer, cfg.optim.optimizer)
        else:
            name_optimizer = "{}_for_sx_{}_for_sw_{}_for_others".format(cfg.optim.Qparam_x_optimizer, cfg.optim.Qparam_w_optimizer, cfg.optim.optimizer)
    else:
        name_optimizer = f"{cfg.optim.optimizer}_for_all_parms"

    if cfg.scheduler.lr_scheduler == "CosineAnnealing":
        name_lr_sch = "Cos"
    else:
        name_lr_sch = cfg.scheduler.lr_scheduler

    if cfg.criterion.l1_reg:
        name_l1_reg = f"w_{cfg.criterion.l1_weighting}_l1_reg_for_s_{cfg.scheduler.l1_reg_scheduler}"
    else:
        name_l1_reg = "wo_l1_reg_for_s"

    if cfg.quant.weight_norm != None:
        name_wn = "w_" + cfg.quant.weight_norm
    else:
        name_wn = "wo_WN"

    if cfg.optim.SGD.nesterov:
        name_nesterov = "w_nv"
    else:
        name_nesterov = "wo_nv"

    if cfg.quant.x_grad_scale_mode == "LSQ_grad_scale":
        name_x_grad_scale = "LSQ_gs"
    else:
        name_x_grad_scale = "wo_gs"

    if cfg.quant.w_grad_scale_mode == "LSQ_grad_scale":
        name_w_grad_scale = "LSQ_gs"
    else:
        name_w_grad_scale = "wo_gs"

    num_bits = "w" + str(cfg.quant.w_num_bits) + "_x" + str(cfg.quant.x_num_bits)

    if cfg.bit_selection:
        bit_selection = 'bit_selection'
        bit_list = cfg.bitselection.bit_list  # Example bit widths include [2, 4, 8].
        bit_list_for_last_layer = cfg.bitselection.bit_list_for_last_layer

        if cfg.bitselection.bit_list == cfg.bitselection.bit_list_for_last_layer:
            bit_selection += '_' + 'b' + '-'.join(map(str, bit_list))
        else:
            bit_selection += '_' + 'b' + '-'.join(map(str, bit_list)) + '_last_layer_' + 'b' + '-'.join(map(str, bit_list_for_last_layer))

        if cfg.bitselection.search_method == 'global':
            search_method = 'global_search'
        elif cfg.bitselection.search_method == 'local':
            search_method = f'{cfg.bitselection.search_method}_search_radius{cfg.bitselection.local_size_radius}'
        elif cfg.bitselection.search_method == 'random_block':
            search_method = 'random_block_search' + f'update_blocks_{cfg.bitselection.num_update_blocks}'
        elif cfg.bitselection.search_method == 'random_block_v2':
            search_method = 'random_block_v2_search' + f'update_blocks_{cfg.bitselection.num_update_blocks}'
        else:
            search_method = cfg.bitselection.search_method + '_search'

        if cfg.bitselection.update_scale:
            search_method += '_update_scale'
        else:
            search_method += '_wo_update_scale'

        if cfg.bitselection.recloss_opt:
            search_method += '_recloss_opt'
            search_method += f'_niter_{cfg.bitselection.niter_in_recloss_opt}'
        if cfg.bitselection.recloss_opt_first_epoch:
            search_method += '_first_epoch'
            search_method += f'_niter_{cfg.bitselection.niter_in_recloss_opt_first_epoch}'

        bit_selection += '_' + search_method + '_epochs' + str(cfg.bitselection.max_epochs_for_bit_selection)

        resource_constraint = cfg.bitselection.resource_method
        if cfg.bitselection.custom_resource is None:
            if cfg.bitselection.resource_constraint is None:
                resource_constraint += '_' + str(cfg.bitselection.resource_bit) + 'bit_f' + str(cfg.bitselection.first_layer_resource_bit) + 'bit_l' + str(cfg.bitselection.last_layer_resource_bit) + 'bit'
            else:
                resource_constraint += '_total' + str(cfg.bitselection.resource_constraint) + 'bit'
        else:
            resource_constraint += '_' + 'custom_resource'

        if cfg.bitselection.var_x:
            name_var_x = 'var_x'
        else:
            name_var_x = 'fix_x'
        if cfg.bitselection.var_w:
            name_var_w = 'var_w'
        else:
            name_var_w = 'fix_w'

        init_bit = 'init_bit' + str(cfg.bitselection.init_bit)

        sweep_list = cfg.bitselection.sweep_list
        if cfg.bitselection.sweep_list != []:
            sweep_list_str = '_'.join(map(str, sweep_list))
            sweep_list_name = 'sweep_list' + sweep_list_str
        else:
            sweep_list_name = 'only_largest_updatesize'

        if cfg.bitselection.x_fix_first_last_layer and cfg.bitselection.w_fix_first_last_layer:
            fix_first_last_layer = 'fix_first_last_layer'
        elif cfg.bitselection.x_fix_first_last_layer:
            fix_first_last_layer = 'x_fix_first_last_layer'
        elif cfg.bitselection.w_fix_first_last_layer:
            fix_first_last_layer = 'w_fix_first_last_layer'
        else:
            fix_first_last_layer = 'wo_fix_first_last_layer'

        blocks = "block" + "_".join(cfg.bitselection.target_class_bit_selection)
        blocks += '_epsilon' + str(cfg.bitselection.epsilon)

        bit_selection += f'_{resource_constraint}' + f'_{name_var_w}' + f'_{name_var_x}' + f'_{init_bit}' + f'_{fix_first_last_layer}' + f'_{sweep_list_name}' + f'_{blocks}'

    else:
        bit_selection = 'UP'

    model_name = cfg.model.name
    if cfg.model.init_from is not None:
        model_name += f'_like'


    ex_name = ('{0}/{1}/{2}/{3}/{4}/{5}_{6}_lr{7}_wd{8}_xslr{9}_wslr{10}_xswd{11}_wswd{12}_w_{13}_x_{14}_{15}_inum{16}-{17}'
              .format(model_name, name_initializer, name_quant_mode, num_bits, bit_selection, name_optimizer, name_lr_sch,
                      str(cfg.optim.lr), str(cfg.optim.weight_decay), str(cfg.optim.x_Qparam_lr), str(cfg.optim.w_Qparam_lr),
                      str(cfg.optim.x_Qparam_wd),str(cfg.optim.w_Qparam_wd),
                      name_w_grad_scale,  name_x_grad_scale,   cfg.model.init_num,
                      name_action, str(cfg.path.train_id)))

    return ex_name