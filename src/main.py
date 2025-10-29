from option import parse_args
from experiment import Experiment

def main():
    cfg = parse_args()
    exp = Experiment(cfg)
    exp.run()

if __name__ == '__main__':
    main()