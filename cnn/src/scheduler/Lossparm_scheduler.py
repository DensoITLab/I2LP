import math
import logging
logger = logging.getLogger('I2LP.trainer.loss_hyperparm_scheduler')


class ConstantScheduler(object):
    def __init__(self, loss,  loss_parm_name, init_val=0.001):
        self.init_val = init_val
        self.loss = loss
        self.parm_name = loss_parm_name
        setattr(self.loss, self.parm_name, self.init_val)
        logger.info(f"{loss_parm_name} in Constant={self.loss.beta}" )
        super(ConstantScheduler, self).__init__()

    def step(self):
        setattr(self.loss, self.parm_name, self.init_val)

    def state_dict(self):
        return {
            "init_val": self.init_val,
        }

    def load_state_dict(self, state_dict):
        self.init_val = state_dict["init_val"]

class CosineAnnealingScheduler(object):
    def __init__(self, loss, loss_parm_name, init_val, T_max, last_val=0, last_epoch=0):
        self.init_val = init_val
        self.loss = loss
        self.parm_name = loss_parm_name
        setattr(self.loss, self.parm_name, self.init_val)
        self.T_max = T_max
        self.last_val = last_val
        self.last_epoch = last_epoch
        super(CosineAnnealingScheduler, self).__init__()
        logger.info(f"{self.parm_name} in init ={getattr(self.loss, self.parm_name)}")

    def step(self):
        self.last_epoch += 1
        self.curr_val = self.get_val ()

        setattr(self.loss, self.parm_name, self.curr_val)

    def get_val(self):
        if self.last_epoch == 0:
            return self.init_val
        elif self.last_epoch > 0:
            return (self.last_val + (self.init_val - self.last_val) *
                    (1 + math.cos((self.last_epoch) * math.pi / self.T_max)) / 2)

    def state_dict(self):
        return {
            "init_val": self.init_val,
            "last_val": self.last_val,
            "current_val": self.curr_val,
            "T_max": self.T_max,
            "current_step": self.last_epoch,
        }

    def load_state_dict(self, state_dict):
        self.init_val = state_dict["init_val"]
        self.last_val = state_dict["last_val"]
        self.curr_val = state_dict["current_val"]
        self.T_max = state_dict["T_max"]
        self.last_epoch = state_dict["current_step"]

class LinearAnnealingScheduler(object):
    def __init__(self, loss, loss_parm_name, init_val, T_max, last_val=0, last_epoch=0, const_warmup_epoch=0):
        self.init_val = init_val
        self.loss = loss
        self.parm_name = loss_parm_name
        self.T_max = T_max
        self.last_val = last_val
        self.last_epoch = last_epoch
        self.const_warmup_epoch = const_warmup_epoch
        if self.const_warmup_epoch > 0:
            setattr(self.loss, self.parm_name, 0.0)
        else:
            setattr(self.loss, self.parm_name, self.init_val)
        self.curr_val = self.get_val ()
        super(LinearAnnealingScheduler, self).__init__()

    def step(self):
        self.last_epoch += 1
        self.curr_val = self.get_val ()

        setattr(self.loss, self.parm_name, self.curr_val)

    def get_val(self):
        if self.last_epoch < self.const_warmup_epoch:
            return 0.0
        else:
            rel_t = (self.last_epoch -self.const_warmup_epoch) / (self.T_max -self.const_warmup_epoch -1)
            return self.last_val + (self.init_val - self.last_val) * (1 - rel_t)

    def state_dict(self):
        return {
            "init_val": self.init_val,
            "last_val": self.last_val,
            "current_val": self.curr_val,
            "T_max": self.T_max,
            "current_step": self.last_epoch,
        }

    def load_state_dict(self, state_dict):
        self.init_val = state_dict["init_val"]
        self.last_val = state_dict["last_val"]
        self.curr_val = state_dict["current_val"]
        self.T_max = state_dict["T_max"]
        self.last_epoch = state_dict["current_step"]

class ConstantWarmupCosineAnnealingScheduler(object):
    def __init__(self, loss, loss_parm_name, init_val, T_max, const_val=0, last_val=0, const_epoch=5, last_epoch=-1):
        self.init_val = init_val
        self.loss = loss
        self.parm_name = loss_parm_name
        setattr(self.loss, self.parm_name, self.init_val)
        self.T_max = T_max
        self.last_val = last_val
        self.last_epoch = last_epoch
        self.const_epoch = const_epoch
        if const_val == 0:
            self.const_val = self.init_val
        else:
            self.const_val = const_val
        super(ConstantWarmupCosineAnnealingScheduler, self).__init__()

    def step(self, epoch=None):
        if epoch is None:
            self.last_epoch += 1
            if self.last_epoch < self.const_epoch:
                self.curr_val = self.const_val
            else:
                self.curr_val = self.get_val ()

        setattr(self.loss, self.parm_name, self.curr_val)
        logger.info(f"parm in ConstantWarmup={self.curr_val}")

    def get_val(self):
        if (self.last_epoch - self.const_epoch) == 0:
            return self.init_val
        elif (self.last_epoch - self.const_epoch) > 0:
            return (self.last_val + (self.init_val - self.last_val) *
                    (1 + math.cos((self.last_epoch - self.const_epoch) * math.pi / (self.T_max - self.const_epoch))) / 2)

    def state_dict(self):
        return {
            "init_val": self.init_val,
            "last_val": self.last_val,
            "current_val": self.curr_val,
            "T_max": self.T_max,
            "current_step": self.last_epoch,
        }

    def load_state_dict(self, state_dict):
        self.init_val = state_dict["init_val"]
        self.last_val = state_dict["last_val"]
        self.curr_val = state_dict["current_val"]
        self.T_max = state_dict["T_max"]
        self.last_epoch = state_dict["current_step"]


class LinearWarmupCosineAnnealingScheduler(object):
    def __init__(self, loss, loss_parm_name, init_val, T_max, const_val=0, last_val=0, const_epoch=5, last_epoch=-1):
        self.init_val = init_val
        self.loss = loss
        self.parm_name = loss_parm_name
        setattr(self.loss, self.parm_name, self.init_val)
        self.T_max = T_max
        self.last_val = last_val
        self.last_epoch = last_epoch
        self.const_epoch = const_epoch
        self.const_val = const_val
        super(LinearWarmupCosineAnnealingScheduler, self).__init__()

    def step(self, epoch=None):
        if epoch is None:
            self.last_epoch += 1
            if self.last_epoch < self.const_epoch:
                self.curr_val = (self.const_val + (self.last_epoch + 1) *
                                   (self.init_val - self.const_val) / (self.const_epoch))

            else:
                self.curr_val = self.get_val()

        setattr(self.loss, self.parm_name, self.curr_val)
        logger.info(f"{self.parm_name} in LinearWarmup={self.curr_val}")

    def get_val(self):
        if (self.last_epoch - self.const_epoch) == 0:
            return self.init_val
        elif (self.last_epoch - self.const_epoch) > 0:
            return (self.last_val + (self.init_val - self.last_val) *
                    (1 + math.cos((self.last_epoch - self.const_epoch) * math.pi / (self.T_max - self.const_epoch))) / 2)
        elif ((self.last_epoch - self.const_epoch) - 1 - self.T_max) % (2 * self.T_max) == 0:
            return (self.curr_val + (self.init_val - self.last_val) *
                    (1 - math.cos(math.pi / (self.T_max - self.const_epoch))) / 2)

    def state_dict(self):
        return {
            "init_val": self.init_val,
            "last_val": self.last_val,
            "current_val": self.curr_val,
            "T_max": self.T_max,
            "current_step": self.last_epoch,
        }

    def load_state_dict(self, state_dict):
        self.init_val = state_dict["init_val"]
        self.last_val = state_dict["last_val"]
        self.curr_val = state_dict["current_val"]
        self.T_max = state_dict["T_max"]
        self.last_epoch = state_dict["current_step"]

def scheduler_class(scheduler_name, loss, loss_parm_name, init_val, epochs, last_val=0.0):
    logger.info(f"Scheduler: {scheduler_name}, loss_parm_name: {loss_parm_name}, init_val: {init_val}, epochs: {epochs}, last_val: {last_val}")
    if scheduler_name == "Constant":
        scheduler = ConstantScheduler(loss, loss_parm_name, init_val=init_val)
    elif scheduler_name == "CosineAnnealing":
        scheduler = CosineAnnealingScheduler(loss, loss_parm_name, init_val=init_val, T_max=epochs, last_val=last_val)
    elif scheduler_name == "LinearAnnealing":
        scheduler = LinearAnnealingScheduler(loss, loss_parm_name, init_val=init_val, T_max=epochs, last_val=last_val, const_warmup_epoch=int(0.2 * epochs))
    elif scheduler_name == "ConstWarmupCosineGrowth": #  and last_val corresponds to end_val
        scheduler = ConstantWarmupCosineAnnealingScheduler(loss, loss_parm_name,  init_val=init_val, last_val=last_val, const_epoch=int(0.2 * epochs), T_max=epochs)
    elif scheduler_name == "LinearWarmupCosineAnnealing":
        scheduler = LinearWarmupCosineAnnealingScheduler(loss, loss_parm_name, init_val=init_val, T_max=epochs, last_val=last_val)
    else:
        logger.info(f"{scheduler_name} : Non-Implemented Scheduler")
        scheduler = None
    return scheduler
