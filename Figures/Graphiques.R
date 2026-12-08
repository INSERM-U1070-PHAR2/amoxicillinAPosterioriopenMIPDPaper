library(dplyr)
library(ggplot2)
library(patchwork)
library(tidyr)
library(purrr)
library(tidyverse)
library(here)


here::i_am("amoxicillinAPosterioriopenMIPDPaper/Figures/Graphiques.R")

# Multiple observations
Multiple_observations_raw <- read.csv(here("amoxicillinAPosterioriopenMIPDPaper/MIPD/Multiple_observations.csv"))

Multiple_observations_raw <- Multiple_observations_raw %>%
  group_by(Method, Obs) %>%
  mutate(
    Parameter = ifelse(
      Parameter == "CMIN" & value == max(value[Parameter == "CMIN"], na.rm = TRUE) &
        sum(Parameter == "CMIN") > 1,
      "LLOQ",
      Parameter)) %>%
  ungroup()

Multiple_observations <- Multiple_observations_raw %>%
  filter(Parameter != "TOVERMIC") %>%
  filter(Parameter != "LLOQ") %>%
  filter(Parameter != "CL") %>%
  filter(Parameter != "Vc") %>%
  filter(Parameter != "Q") %>%
  filter(Parameter != "Vp") %>%
  filter(!Method %in% c("Carlier", "Fournier", "Mellon", "Rambaud", "NN_ODE")) %>%
  mutate(
    Parameter = factor(Parameter, levels = c("AUC", "CMAX", "CMIN")),
    Method = factor(
      Method,
      levels = c( "Averaging", "XGBoost", "NN", "LSTM", "SMINN")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10)))

mult_obs <- ggplot(
  Multiple_observations,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  facet_grid(
    rows = vars(Parameter)) +
  scale_y_continuous(
    limits = c(0, 100),
    breaks = seq(0, 100, by = 10),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "rRMSE (%)") +
  theme_bw(base_size = 15) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 17,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

mult_obs

ggsave(here("amoxicillinAPosterioriopenMIPDPaper/Figures/Multiple_observations.jpg"), plot = mult_obs, width = 8, height = 10, units = "in", dpi = 600)

Multiple_observations_raw <- read.csv(here("amoxicillinAPosterioriopenMIPDPaper/MIPD/Multiple_observations.csv"))

Multiple_observations_raw <- Multiple_observations_raw %>%
  group_by(Method, Obs) %>%
  mutate(
    Parameter = ifelse(
      Parameter == "CMIN" & value == max(value[Parameter == "CMIN"], na.rm = TRUE) &
        sum(Parameter == "CMIN") > 1,
      "LLOQ",
      Parameter)) %>%
  ungroup()

Multiple_observations <- Multiple_observations_raw %>%
  filter(Parameter != "TOVERMIC") %>%
  filter(Parameter != "LLOQ") %>%
  filter(Parameter != "CL") %>%
  filter(Parameter != "Vc") %>%
  filter(Parameter != "Q") %>%
  filter(Parameter != "Vp") %>%
  mutate(
    Parameter = factor(Parameter, levels = c("AUC", "CMAX", "CMIN")),
    Method = factor(
      Method,
      levels = c("Averaging", "Carlier", "Fournier", "Mellon", "Rambaud", "XGBoost", "NN", "LSTM", "SMINN", "NN_ODE")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10)))

mult_obs_single <- ggplot(
  Multiple_observations,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  facet_grid(
    rows = vars(Parameter)) +
  scale_y_continuous(
    limits = c(0, 100),
    breaks = seq(0, 100, by = 10),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "rRMSE (%)") +
  theme_bw(base_size = 15) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 17,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

mult_obs_single

ggsave(here("amoxicillinAPosterioriopenMIPDPaper/Figures/Multiple_observations_single_model.jpg"), plot = mult_obs_single, width = 8, height = 10, units = "in", dpi = 600)


Multiple_observations_raw <- read.csv(here("amoxicillinAPosterioriopenMIPDPaper/MIPD/Multiple_observations.csv"))

Multiple_observations_raw <- Multiple_observations_raw %>%
  group_by(Method, Obs) %>%
  mutate(
    Parameter = ifelse(
      Parameter == "CMIN" & value == max(value[Parameter == "CMIN"], na.rm = TRUE) &
        sum(Parameter == "CMIN") > 1,
      "LLOQ",
      Parameter)) %>%
  ungroup()

Multiple_observations <- Multiple_observations_raw %>%
  filter(Parameter != "TOVERMIC") %>%
  filter(Parameter != "LLOQ") %>%
  filter(Parameter != "CL") %>%
  filter(Parameter != "Vc") %>%
  filter(Parameter != "Q") %>%
  filter(Parameter != "Vp") %>%
  mutate(
    Parameter = factor(Parameter, levels = c("AUC", "CMAX", "CMIN")),
    Method = factor(
      Method,
      levels = c("Averaging", "Carlier", "Fournier", "Mellon", "Rambaud", "XGBoost", "NN", "LSTM", "SMINN", "NN_ODE")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10))) %>%
  filter(Obs == 1)

mult_obs <- ggplot(
  Multiple_observations,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  facet_grid(
    rows = vars(Parameter)) +
  scale_y_continuous(
    limits = c(0, 100),
    breaks = seq(0, 100, by = 10),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "rRMSE (%)") +
  theme_bw(base_size = 15) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 17,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

mult_obs

ggsave(here("amoxicillinAPosterioriopenMIPDPaper/Figures/Multiple_observations_single_model_1obs.jpg"), plot = mult_obs, width = 8, height = 10, units = "in", dpi = 600)


# LLOQ
Multiple_observations_LLOQ <- Multiple_observations_raw %>%
  filter(Parameter == "LLOQ") %>%
  mutate(value = 100 - value) %>%
  mutate(
    Method = factor(
      Method,
      levels = c("Averaging", "Carlier", "Fournier", "Mellon", "Rambaud", "XGBoost", "NN", "LSTM", "SMINN","NN_ODE")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10)))

lloq <- ggplot(
  Multiple_observations_LLOQ,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  scale_y_continuous(
    limits = c(0, 100),
    breaks = seq(0, 100, by = 10),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "Incorrectly predicted BLOQ (%)") +
  theme_bw(base_size = 15) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 17,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

lloq

ggsave(here("amoxicillinAPosterioriopenMIPDPaper/Figures/LLOQ.jpg"), plot = lloq, width = 8, height = 5, units = "in", dpi = 600)



typical_subjects <- read.csv(here("amoxicillinAPosterioriopenMIPDPaper/MIPD/typical_subjects.csv"))

colours_typical <- c("Carlier" = "blue", "Fournier" = "cyan3", "Mellon" = "violet", "Rambaud" = "#619cff","Averaging" = "darkmagenta", "SMINN" = "#A91A27",  "LSTM"  = "darkorange4", "NN_ODE" = "#f37735", "True" = "chartreuse2" )

typical_long <- typical_subjects %>%
  pivot_longer(
    cols = c(Averaging, Carlier, Fournier, Mellon,
             Rambaud, LSTM, SMINN, NN_ODE, True),
    names_to = "Method",
    values_to = "Concentration")
   #filter(!Method %in% c("Carlier", "Fournier", "Mellon", "Rambaud", "NN_ODE"))

ID_labels <- c(
  "10007" = "Carlier",
  "10008" = "Fournier",
  "10009" = "Mellon",
  "10010" = "Rambaud"
)

typical <- ggplot(
  typical_long,
  aes(x = time, y = Concentration, color = Method)) +
  geom_line(linewidth = 1) +
  facet_wrap(~ ID, ncol = 2, labeller = labeller(ID = ID_labels)) +
  scale_color_manual(values = colours_typical) +
  scale_y_log10(limits = c(1e-1, 125)) +
  labs(
    title = "Concentration profiles for typical subjects",
    x = "Time (h)",
    y = "Concentration (mg/L)",
    color = NULL) +
  theme_bw(base_size = 14) +
  theme(legend.position = "bottom",
    strip.text = element_text(face = "bold"))

typical

ggsave(here("amoxicillinAPosterioriopenMIPDPaper/Figures/typical_subjects_single.jpg"), plot = typical, width = 10, height = 8, units = "in", dpi = 600)



typical_long_av <- typical_subjects %>%
  pivot_longer(
    cols = c(Averaging, LSTM, SMINN, True),
    names_to = "Method",
    values_to = "Concentration")
#filter(!Method %in% c("Carlier", "Fournier", "Mellon", "Rambaud", "NN_ODE"))


typical_av <- ggplot(
  typical_long_av,
  aes(x = time, y = Concentration, color = Method)) +
  geom_line(linewidth = 1) +
  facet_wrap(~ ID, ncol = 2, labeller = labeller(ID = ID_labels)) +
  scale_color_manual(values = colours_typical) +
  scale_y_log10(limits = c(1e-1, 125)) +
  labs(
    title = "Concentration profiles for typical subjects",
    x = "Time (h)",
    y = "Concentration (mg/L)",
    color = NULL) +
  theme_bw(base_size = 14) +
  theme(legend.position = "bottom",
        strip.text = element_text(face = "bold"))

typical_av

ggsave(here("amoxicillinAPosterioriopenMIPDPaper/Figures/typical_subjects.jpg"), plot = typical_av, width = 10, height = 8, units = "in", dpi = 600)

