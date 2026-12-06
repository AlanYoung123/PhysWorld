import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Encoder, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.ReLU()
        )
        self.output_size = output_size

    def forward(self, x):
        s = x.size()
        x = self.model(x.view(-1, s[-1]))
        return x.view(list(s[:-1]) + [self.output_size])


class Propagator(nn.Module):
    def __init__(self, input_size, output_size):
        super(Propagator, self).__init__()

        self.linear = nn.Linear(input_size, output_size)
        # self.linear_2 = nn.Linear(output_size, output_size)
        self.relu = nn.ReLU()
        self.output_size = output_size

    def forward(self, x, res=None):
        s_x = x.size()

        x = self.linear(x.view(-1, s_x[-1]))
        # x = self.relu(x)
        # x = self.linear_2(x)

        if res is not None:
            s_res = res.size()
            x += res.view(-1, s_res[-1])

        x = self.relu(x).view(list(s_x[:-1]) + [self.output_size])
        return x


class ParticlePredictor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ParticlePredictor, self).__init__()

        self.linear_0 = nn.Linear(input_size, hidden_size)
        self.linear_1 = nn.Linear(hidden_size, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.output_size = output_size

    def forward(self, x):
        s_x = x.size()

        x = x.view(-1, s_x[-1])
        x = self.relu(self.linear_0(x))
        x = self.relu(self.linear_1(x))

        return self.linear_2(x).view(list(s_x[:-1]) + [self.output_size])


class DynamicsPredictorMyMultiLayer(nn.Module):
    def __init__(self, model_config, device):
        super(DynamicsPredictorMyMultiLayer, self).__init__()
        self.model_config = model_config
        self.device = device
        self.nf_particle = model_config['nf_particle']
        self.nf_relation = model_config['nf_relation']
        self.nf_effect = model_config['nf_effect']
        self.motion_clamp = 100.0
        self.motion_dim = model_config.get('motion_dim', 0)
        self.E_dim = model_config.get('E_dim', 0)
        self.collider_distance_dim = model_config.get('collider_distance_dim', 0)
        self.friction_dim = model_config.get('friction_dim', 0)
        self.elas_dim = model_config.get('elas_dim', 0)

        input_dim = (model_config['n_his'] * model_config['state_dim'] +
                     (model_config['n_his'] - 1) * self.motion_dim +
                     model_config['attr_dim'] + model_config['action_dim'] +
                     self.E_dim +
                     self.collider_distance_dim + self.friction_dim + self.elas_dim)

        self.particle_encoder = Encoder(input_dim, self.nf_particle, self.nf_effect)
        rel_input_dim = model_config['rel_attr_dim'] * 2 + model_config['rel_group_dim'] + \
                        model_config['rel_distance_dim'] * model_config['n_his']
        self.relation_encoder = Encoder(rel_input_dim, self.nf_relation, self.nf_effect)

        self.pstep = model_config['pstep']
        # self.particle_propagator = Propagator(self.nf_effect * 2, self.nf_effect)
        self.particle_propagators = nn.ModuleList([
            Propagator(self.nf_effect * 2, self.nf_effect)
            for _ in range(self.pstep)
        ])
        self.relation_propagators = nn.ModuleList([
            Propagator(self.nf_effect * 3, self.nf_effect)
            for _ in range(self.pstep)
        ])
        # self.relation_propagator = Propagator(self.nf_effect * 3, self.nf_effect)

        self.non_rigid_predictor = ParticlePredictor(self.nf_effect, self.nf_effect, 3)

        if model_config['verbose']:
            print("DynamicsPredictorMy with per-step Propagators initialized")
            print(f"Particle input dim: {input_dim}, Relation input dim: {rel_input_dim}")

    def forward(self, state, attrs, Rr, Rs, p_instance, action=None, **kwargs):
        n_his = self.model_config['n_his']
        B, N = attrs.size(0), attrs.size(1)
        n_instance = p_instance.size(2)
        n_p = p_instance.size(1)
        n_s = attrs.size(1) - n_p
        n_rel = Rr.size(1)
        state_dim = state.size(3)

        Rr_t = Rr.transpose(1, 2).contiguous()
        Rs_t = Rs.transpose(1, 2).contiguous()
        state_t = state.transpose(1, 2).contiguous().view(B, N, n_his * state_dim)
        p_inputs = attrs

        if self.model_config['state_dim'] > 0:
            if self.model_config['state_dim'] == 3:
                p_inputs = torch.cat([p_inputs, state_t], 2)
            elif self.model_config['state_dim'] == 1:
                state_t_xyz = state_t.view(B, N, n_his, state_dim)
                state_t_z = state_t_xyz[:, :, :, 2]
                p_inputs = torch.cat([attrs, state_t_z], 2)

        if self.motion_dim > 0:
            state_t_xyz = state_t.view(B, N, n_his, state_dim)
            motion = state_t_xyz[:, :, 1:] - state_t_xyz[:, :, :-1]
            motion = motion.view(B, N, (n_his - 1) * 3)
            p_inputs = torch.cat([p_inputs, motion], 2)

        if self.model_config['action_dim'] > 0:
            p_inputs = torch.cat([p_inputs, action], 2)

        if self.E_dim > 0:
            p_inputs = torch.cat([p_inputs, kwargs["logE"]], 2)

        if self.collider_distance_dim > 0:
            p_inputs = torch.cat([p_inputs, kwargs["collider_distance"]], 2)

        if self.friction_dim > 0:
            p_inputs = torch.cat([p_inputs, kwargs["friction"]], 2)

        if self.elas_dim > 0:
            p_inputs = torch.cat([p_inputs, kwargs["elas"]], 2)

        rel_inputs = torch.empty((B, n_rel, 0), dtype=torch.float32, device=state.device)

        if self.model_config['rel_attr_dim'] > 0:
            attrs_r = Rr.bmm(attrs)
            attrs_s = Rs.bmm(attrs)
            rel_inputs = torch.cat([rel_inputs, attrs_r, attrs_s], 2)

        if self.model_config['rel_group_dim'] > 0:
            g = torch.cat([
                p_instance,
                torch.zeros(B, n_s, n_instance, device=state.device),
            ], 1)
            group_r = Rr.bmm(g)
            group_s = Rs.bmm(g)
            group_diff = torch.sum(torch.abs(group_r - group_s), 2, keepdim=True)
            rel_inputs = torch.cat([rel_inputs, group_diff], 2)

        if self.model_config['rel_distance_dim'] > 0:
            pos_r = Rr.bmm(state_t)
            pos_s = Rs.bmm(state_t)
            pos_diff = pos_r - pos_s
            rel_inputs = torch.cat([rel_inputs, pos_diff], 2)

        particle_encode = self.particle_encoder(p_inputs)
        particle_effect = particle_encode
        relation_encode = self.relation_encoder(rel_inputs)

        for i in range(self.pstep):
            effect_r = Rr.bmm(particle_effect)
            effect_s = Rs.bmm(particle_effect)

            effect_rel = self.relation_propagators[i](
                torch.cat([relation_encode, effect_r, effect_s], 2))
            # effect_rel = self.relation_propagator(torch.cat([relation_encode, effect_r, effect_s], 2))

            effect_rel_agg = Rr_t.bmm(effect_rel)

            particle_effect = self.particle_propagators[i](
                torch.cat([particle_encode, effect_rel_agg], 2),
                res=particle_effect)
            # particle_effect = self.particle_propagator(torch.cat([particle_encode, effect_rel_agg], 2), res=particle_effect)

        pred_motion = self.non_rigid_predictor(particle_effect[:, :n_p].contiguous())
        pred_pos = state[:, -1, :n_p] + torch.clamp(pred_motion, max=self.motion_clamp, min=-self.motion_clamp)

        return pred_pos, pred_motion
