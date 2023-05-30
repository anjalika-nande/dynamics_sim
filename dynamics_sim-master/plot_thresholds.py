import matplotlib.pyplot as plt
import numpy
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.ticker import LinearLocator, FormatStrFormatter
import math
import copy
from plotHelperFunct import *

redBlueShades = [(229, 0, 15), (206, 3, 32), (183, 7, 50), (160, 11, 67), (137, 15, 85), (114, 19, 103), (91, 22, 120),
                 (68, 26, 138), (45, 30, 155), (22, 34, 173)]
redBlueShades.reverse()


expandRBShades = []
for idx, shade in enumerate(redBlueShades):
    expandRBShades.append(shade)

    if idx != len(redBlueShades) - 1:
        blendShade = tuple([shade[tupIdx] + redBlueShades[idx + 1][tupIdx] for tupIdx in range(3)])
        blendShade = tuple([blendShade[tupIdx] / 2 for tupIdx in range(3)])
        expandRBShades.append(blendShade)

superExpandRBShades = []
for idx, shade in enumerate(redBlueShades):
    superExpandRBShades.append(shade)

    if idx != len(redBlueShades) - 1:
        blendShade = tuple([redBlueShades[idx + 1][tupIdx] - shade[tupIdx] for tupIdx in range(3)])
        stepShade = tuple([blendShade[tupIdx] / 11 for tupIdx in range(3)])
        newShade = shade

        for i in range(10):
            newShade = tuple([newShade[tupIdx] + stepShade[tupIdx] for tupIdx in range(3)])
            superExpandRBShades.append(newShade)

class GraphOptions:
    COLORS_KEY = 'colors'
    RED_TO_BLUE_COLORS_KEY = 'Red to Blue gradient'
    EXPAND_RB_COLORS_KEY = 'Red to Blue gradient expanded'
    SUPER_EXPAND_RB_COLORS_KEY = 'Red to Blue with 100 colors'
    EXTRA_COLORS = 'extra colors if more than 7 to be shown'
    Y_LABEL_KEY = 'y_label'
    LEGEND_LOCATION_KEY = 'legend_location'
    SHOW_GRID_KEY = 'grid'
    LEGEND_LABELS_KEY = 'legend_labels'
    TITLE_KEY = 'title'
    MARKERS_KEY = 'markers'
    NO_MARKERS_KEY = 'hide_markers'
    PLAYER_TYPES = 'Group certain graphs'

    default = {COLORS_KEY: ['Cyan', 'Blue', 'Green', 'Yellow', 'Red', 'Magenta', 'Black', 'BlueViolet', 'Crimson', 'Indigo'] * 5,  # If extra colors needed it repeats
               RED_TO_BLUE_COLORS_KEY: [(value[0]/255, value[1]/255, value[2]/255) for value in redBlueShades],
               EXPAND_RB_COLORS_KEY: [(value[0] / 255, value[1] / 255, value[2] / 255) for value in expandRBShades],
               SUPER_EXPAND_RB_COLORS_KEY: [(value[0] / 255, value[1] / 255, value[2] / 255) for value in superExpandRBShades],
               MARKERS_KEY: "o.v8sh+xD|_ ",
               NO_MARKERS_KEY: False,
               Y_LABEL_KEY: "Proportion of Population",
               LEGEND_LOCATION_KEY: 'upper right',
               SHOW_GRID_KEY: True,
               TITLE_KEY: lambda player_i: "Population Dynamics for Player %d" % player_i,
               LEGEND_LABELS_KEY: lambda graph_i, cat_i: "X_%d,%d" % (graph_i, cat_i),
               PLAYER_TYPES: False}


def _append_options(options):
    old_options = GraphOptions.default.copy()
    if options is not None:
        old_options.update(options)
    return old_options


def plot_thresholds(data, x_label, x_values, y_label, title_i, num_categories, graph_options=None, yBot=None):
    """
    support for multiple 2d arrays, each as an entry in the data array
    All data should be normalized before being passed in
    """
    global colors

    n_x = len(x_values)
    for state_i, n_cats in zip(data, num_categories):
        n, s = state_i.shape
        assert n == n_x
        assert s == n_cats

    graph_options = _append_options(graph_options)

    fontsize = 20
    if 'smallFont' in graph_options or 'smallfont' in graph_options:
        fontsize = 18
    elif 'largeFont' in graph_options or 'largefont' in graph_options:
        fontsize = 30


    #Determine coloration
    if 'shading' in graph_options:
        shading = graph_options['shading'].lower()
        if ',' in shading:
            color, different = graph_options['shading'].split(',')
            different = int(different)
        else:
            color = shading
            different = 10

        shading = [value / different for value in range(different)]
        lightShading = [value / (different * 3) for value in range(different)]

        if color == 'blue':
            colors = [(lightShading[idx], lightShading[idx], value) for idx, value in enumerate(shading)]
        elif color == 'green':
            colors = [(lightShading[idx], value, lightShading[idx]) for idx, value in enumerate(shading)]
        elif color == 'red':
            colors = [(value, lightShading[idx], lightShading[idx]) for idx, value in enumerate(shading)]
        elif color == 'redblue':
            colors = graph_options[GraphOptions.RED_TO_BLUE_COLORS_KEY]
        elif color == 'expandrb':
            colors = graph_options[GraphOptions.EXPAND_RB_COLORS_KEY]
        elif color == 'superexpandrb':
            colors = graph_options[GraphOptions.SUPER_EXPAND_RB_COLORS_KEY]
        else:
            print('Please enter a valid color!')
            colors = graph_options[GraphOptions.COLORS_KEY]
    else:
        colors = graph_options[GraphOptions.COLORS_KEY]

    category_labels = graph_options[GraphOptions.LEGEND_LABELS_KEY]
    markers = graph_options[GraphOptions.MARKERS_KEY]

    if graph_options[GraphOptions.PLAYER_TYPES]:
        print("not implemented")
    else:
        # graph the results
        for i, data_i in enumerate(data):
            rawData = copy.deepcopy(data_i)
            fig=plt.figure(i)
            plt.title(title_i(i))

            if 'area' in graph_options:
                stackProportions(data_i)

            if 'normalize' in graph_options:
                x_values = normalize(x_values, graph_options['normalize'])

            # iterate over all the generations
            num_xs, n_cats = data_i.shape

            if n_cats > len(colors):
                factor = int(n_cats / len(colors)) + 1

                newColors = []
                for idx, color in enumerate(colors):
                    if idx != len(colors) - 1:
                        for i in range(factor):
                            newColors.append(colorAvg([colors[idx], colors[idx+1]], [(factor - i) / factor, i/ factor]))

                newColors.append(colors[-1])

                colors = newColors

            if yBot is None:
                plt.ylim([-0.01, 1.01])
            else:
                plt.ylim([yBot, 1.01])

            plt.xlim([x_values[0], x_values[-1]])

            plt.ylabel(y_label, fontsize=fontsize, fontweight='bold')
            plt.xlabel(x_label, fontsize=fontsize, fontweight='bold')
            plt.tick_params(axis='both', which='major', labelsize=fontsize)
            plt.grid(graph_options[GraphOptions.SHOW_GRID_KEY])

            # iterate over all the categories
            for cat_i in range(n_cats):
                if graph_options[GraphOptions.NO_MARKERS_KEY]:
                    marker = ' '
                else:
                    marker = markers[cat_i // n_cats]

                if 'area' in graph_options:
                    if cat_i == 0:
                        plt.fill_between(x_values, data_i[:, cat_i], 0, color=colors[cat_i % n_cats])
                    else:
                        plt.fill_between(x_values, data_i[:, cat_i], data_i[:, cat_i-1], color=colors[cat_i % n_cats])

                plt.plot(x_values, data_i[:, cat_i], c=colors[cat_i % n_cats], lw=2, marker=marker)

            labels = [category_labels(i, j) for j in range(n_cats)]

            legend = plt.legend(labels, loc=graph_options[GraphOptions.LEGEND_LOCATION_KEY], fontsize=fontsize,prop={'size': 10})
            if 'nolegend' in graph_options or 'noLegend' in graph_options:
                legend.remove()

            if 'lineArray' in graph_options:
                graphLines(graph_options['lineArray'], plt)
            if 'meanStratLine' in graph_options:
                for genNumber, gen in enumerate(rawData):
                    avgColor = colorAvg(colors, gen)
                    line = [genNumber, genNumber + 1, yBot + 0.025, yBot + 0.025]
                    graph_options['colorLineArray'][i].append([line, avgColor])
            if 'colorLineArray' in graph_options:
                graphColoredLines(graph_options['colorLineArray'][i], plt, colors)
            if 'textList' in graph_options:
                plotText(graph_options['textList'], plt, fontsize=fontsize)
            # Option to save figure in any file format. Default is png
            #fig.savefig('%s.png'%labels[0], bbox_inches='tight')

    plt.show()


def plot_contour_data_set(data, y_label, y_values, x_label, x_values, z_label, title, num_categories, graph_options=None):
    fontsize = 18

    # Note it seems as though the x and y values are switched for contour plots

    graph_options = _append_options(graph_options)
    category_labels = graph_options[GraphOptions.LEGEND_LABELS_KEY]
    plt.close('all')

    colors = graph_options[GraphOptions.RED_TO_BLUE_COLORS_KEY]

    # Iterate over all categories
    orig_x_values = x_values
    x_values = numpy.array(x_values)
    y_values.reverse()
    y_values = numpy.array(y_values)
    #y_values[-1] = "DWOL"

    levels = [x/len(colors) for x in range(len(colors)+1)]

    cs = plt.contourf(x_values, y_values, data, levels, colors=colors)

    plt.colorbar(cs)
    plt.title('Resulting Strategies', fontsize=fontsize)  # , fontweight='bold'
    plt.xlabel(x_label, fontsize=fontsize)  # , fontweight='bold'
    plt.ylabel(y_label, fontsize=fontsize)  # , fontweight='bold'

    if len(x_values) < 5:
        plt.xticks(x_values, ["DWOL"] + orig_x_values[1:])
        plt.xticks(y_values, ["CWOL"] + orig_x_values[:-1])
    else:
        limited_x_values = [0.5, 0.6, 0.7, 0.8, 0.9, 1]
        new_x_values = ["DWOL"] + limited_x_values[1:]
        plt.xticks(limited_x_values, new_x_values)

        limited_y_values = [0.5, 0.4, 0.3, 0.2, 0.1, 0]
        new_y_values = ["CWOL"] + limited_y_values[1:]
        plt.yticks(limited_y_values, new_y_values)
    plt.tick_params(axis='both', which='major', labelsize=fontsize)


    plt.tight_layout()
    save_location = "C:/Users/pinga/OneDrive/Desktop/DDM sims/"
    plt.savefig(save_location + 'image.png', dpi=300)
    plt.show()
